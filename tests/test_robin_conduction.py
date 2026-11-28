"""Robin conduction with finite-volume half-cell and external film resistances."""
import numpy as np
import pytest

from tensorfvm.cht.energy import solve_steady_energy, solve_transient_conduction


@pytest.mark.parametrize("vertical", [False, True])
def test_film_series_flux_and_contact_on_stretched_slab(vertical):
    widths = np.array([.1, .4, .2, .3])
    k = np.array([[4., 4., 1., 1.]])
    contacts = np.array([[0., .2, 0.]])
    sides = ("south", "north") if vertical else ("west", "east")
    dx, dy = ([1.], widths) if vertical else (widths, [1.])
    if vertical:
        k = k.T
    dx, dy = np.asarray(dx), np.asarray(dy)
    ny, nx = k.shape
    bc = {s: {"type": "robin", "values": t, "film_coefficient": h}
          for s, t, h in zip(sides, (310., 290.), (12., 3.))}
    contact = {"contact_resistance_y": contacts.T} if vertical else {"contact_resistance_x": contacts}
    temp, info = solve_steady_energy(dx, dy, k, np.zeros((ny,nx+1)), np.zeros((ny+1,nx)),
                                     bc, high_order=False, **contact)
    rate = 20 / (1/12 + .5/4 + .2 + .5 + 1/3)
    bulk = widths/k.ravel()
    expected = 310 - rate*(1/12 + bulk.cumsum() - bulk/2 + [0.,0.,.2,.2])
    np.testing.assert_allclose(temp.ravel(), expected, rtol=0, atol=2e-12)
    for side, sign in zip(sides, (1., -1.)):
        assert abs(info["ledger"].boundary[side] - sign*rate) < 1e-12


def cooling_error(n):
    # The Robin eigenmode cos(2*(x-1/2)) decays at rate 4 for k=C=1.
    dx = np.full(n, 1/n)
    x = (np.arange(n)+.5)/n
    h = 2 * np.tan(1.)
    bc = {side: {"type": "robin", "values": 0., "film_coefficient": h} for side in ("west","east")}
    initial = np.cos(2*(x-.5))
    time = np.linspace(0, .1, n+1)
    result = solve_transient_conduction(dx, [1.], 1., 1., bc, time, initial)
    return np.max(np.abs(result[-1,0] - np.exp(-.4)*initial))


def test_robin_cooling_refinement():
    errors = [cooling_error(n) for n in (16, 32, 64)]
    assert all(a > 3.8*b for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 1e-4


def test_mixed_per_face_films_and_zero_film_balance():
    # T=x+2y on a unit square; exact face heat rates integrate the gradient.
    dx = dy = np.full(3, 1/3)
    x = y = (np.arange(3)+.5)/3
    h = np.array([3., 5., 9.])
    bc = {"west": {"types": ["robin", "dirichlet", "robin"],
                   "values": 2*y - [1/h[0], 0., 1/h[2]], "film_coefficient": h},
          "east": {"type": "dirichlet", "values": 1+2*y},
          "north": {"type": "robin", "values": x+2+2/h, "film_coefficient": h},
          "south": {"type": "neumann", "values": -2.}}
    result, info = solve_steady_energy(dx, dy, np.ones((3,3)), np.zeros((3,4)), np.zeros((4,3)), bc)
    np.testing.assert_allclose(result, x + 2*y[:,None], atol=1e-13)
    assert abs(info["ledger"].boundary["west"] + 1.) < 1e-13
    bc = {"west": {"type": "robin", "values": 25., "film_coefficient": 0.}}
    result = solve_transient_conduction(dx, dy, 1., 1., bc, [0., 1.], 7.)
    np.testing.assert_allclose(result, 7., atol=1e-13)


def test_steady_face_powers_obey_film_and_signed_generation_balance():
    n = 6
    widths = np.full(n, 1/n)
    x = (np.arange(n)+.5)/n
    # T=x*y. West/south have negative inward power, east/north positive.
    bc = {s: {"type":"robin", "film_coefficient":2.,
              "values":-x/2 if s in ("west","south") else 1.5*x}
          for s in ("west","east","south","north")}
    _, info = solve_steady_energy(widths,widths,np.ones((n,n)),np.zeros((n,n+1)),np.zeros((n+1,n)),
                                  bc,high_order=False,return_wall_power=True)
    for s, face in info["wall_power"].items():
        expected = -x/n if s in ("west","south") else x/n
        np.testing.assert_allclose(face, expected, rtol=0, atol=1e-14)
        assert abs(face.sum()-info["ledger"].boundary[s]) < 1e-14


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("jump", [-8., 8.])
def test_steady_interior_power_layered_slab(vertical, jump, record_property):
    widths = np.array([.125, .375, .25, .25])
    strips = np.array([.125, .375, .75])
    normal_k = np.tile([2., 2., .5, .5], (3, 1))
    resistance = np.tile([0., .375, 0.], (3, 1))
    sides = ("west", "east")
    dx, dy, kx, ky = widths, strips, normal_k, 3.
    contact = {"contact_resistance_x": resistance}
    if vertical:
        dx, dy, kx, ky = strips, widths, np.full((4, 3), 3.), normal_k.T
        sides = ("south", "north")
        contact = {"contact_resistance_y": resistance.T}
    bc = {s: {"type": "robin", "values": t, "film_coefficient": h}
          for s, t, h in zip(sides, (10.+jump, 10.), (4., 8.))}
    _, info = solve_steady_energy(dx, dy, kx, np.zeros((len(dy), len(dx)+1)),
                                  np.zeros((len(dy)+1, len(dx))), bc, conductivity_y=ky,
                                  return_wall_power=True, return_interior_power=True, **contact)
    # Series resistance per unit area includes both films, both layers and the contact.
    expected = strips*jump/(1/4 + .5/2 + .375 + .5/.5 + 1/8)
    interior = info["interior_power"]
    assert interior["x"].shape == (len(dy), len(dx)-1)
    assert interior["y"].shape == (len(dy)-1, len(dx))
    axial, lateral = (interior["y"].T, interior["x"]) if vertical else (interior["x"], interior["y"])
    power_error = np.max(np.abs(axial-expected[:, None]))
    wall_mismatch = np.max(np.abs(axial[:, -1]+info["wall_power"][sides[1]]))
    record_property("axial_max_error_w", float(power_error))
    record_property("lateral_max_power_w", float(np.max(np.abs(lateral))))
    record_property("wall_mismatch_w", float(wall_mismatch))
    assert max(power_error, np.max(np.abs(lateral)), wall_mismatch) < 5e-13


def test_steady_conductive_power_excludes_uniform_advective_transport():
    dx, dy = np.array([.25, .5, .25]), np.array([.75])
    flux_x, flux_y = np.full((1, 4), 1.5), np.zeros((2, 3))
    bc = {s: {"type": "dirichlet", "values": 4.} for s in ("west", "east")}
    args = (dx, dy, np.ones((1, 3)), flux_x, flux_y, bc)
    _, default = solve_steady_energy(*args)
    temperature, info = solve_steady_energy(*args, return_interior_power=True)
    assert "interior_power" not in default
    np.testing.assert_allclose(temperature, 4., atol=1e-14, rtol=0.)
    np.testing.assert_allclose(info["interior_power"]["x"], 0., atol=1e-14)
    assert info["interior_power"]["y"].shape == (0, 3)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("jump", [-8., 8.])
def test_steady_face_temperatures_at_resistive_and_perfect_contacts(vertical, jump, record_property):
    widths = np.array([.125, .375, .25, .25])
    strips = np.array([.25, .75])
    normal_k = np.tile([2., 2., .5, .5], (2, 1))
    contact_r = np.tile([0., .375, 0.], (2, 1))
    if vertical:
        dx, dy = strips, widths
        k, ky = np.ones((4, 2)), normal_k.T
        sides = ("south", "north")
        contact = {"contact_resistance_y": contact_r.T}
    else:
        dx, dy = widths, strips
        k, ky = normal_k, .75
        sides = ("west", "east")
        contact = {"contact_resistance_x": contact_r}
    bc = {s: {"type": "dirichlet", "values": t} for s, t in zip(sides, (10.+jump, 10.))}
    _, info = solve_steady_energy(dx, dy, k, np.zeros((len(dy), len(dx)+1)),
                                  np.zeros((len(dy)+1, len(dx))), bc, conductivity_y=ky,
                                  return_interior_traces=True, **contact)
    assert "interior_power" not in info
    q = jump/(.5/2 + .375 + .5/.5)
    # Resistances measured from the first wall to each side of each face.
    upstream = np.array([.125/2, .5/2, .5/2+.375+.25/.5])
    downstream = upstream + contact_r[0]
    a, b = info["interior_traces"]["y" if vertical else "x"]
    if vertical:
        a, b = a.T, b.T
    assert a.shape == b.shape == (2, 3)
    trace_error = max(np.max(abs(a-(10.+jump-q*upstream))),
                      np.max(abs(b-(10.+jump-q*downstream))))
    jump_error = np.max(abs(a-b-q*contact_r))
    record_property("max_trace_error_k", float(trace_error))
    record_property("max_jump_error_k", float(jump_error))
    assert max(trace_error, jump_error) < 5e-13


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
def test_subspacing_contact_jump_from_face_power(vertical, direction, record_property):
    from tensorfvm.cht.energy import interior_contact_temperature_jumps

    widths = np.array([.125, .375, .25, .25])
    strips = np.array([.25, .75])
    k = np.tile([2., 2., .5, .5], (2, 1))
    resistance = np.tile([0., 1e-15, 0.], (2, 1))
    if vertical:
        dx, dy, k = strips, widths, k.T
        contact = dict(contact_resistance_y=resistance.T)
        walls, axis = ("south", "north"), "y"
    else:
        dx, dy = widths, strips
        contact = dict(contact_resistance_x=resistance)
        walls, axis = ("west", "east"), "x"
    bc = {s: dict(type="dirichlet", values=t) for s, t in zip(walls, (300.+direction, 300.))}
    _, info = solve_steady_energy(dx, dy, k, np.zeros((len(dy), len(dx)+1)), np.zeros((len(dy)+1, len(dx))),
                                  bc, return_interior_power=True, return_interior_traces=True, **contact)
    drop = interior_contact_temperature_jumps(dx, dy, info["interior_power"], **contact)
    exact = direction*1e-15/(.5/2+.5/.5+1e-15)
    observed = drop[axis].T if vertical else drop[axis]
    error = np.max(abs(observed[:, 1]/exact-1))
    lower, upper = info["interior_traces"][axis]
    trace_delta = (lower-upper).T if vertical else lower-upper
    record_property("trace_subtraction_max_abs_error_K", np.max(abs(trace_delta[:, 1]-exact)))
    record_property("relative_jump_error", error)
    assert error < 1e-11 and abs(exact) < np.spacing(300.)
    np.testing.assert_array_equal(observed[:, [0, 2]], 0.)
    # A sampled complex power history must retain both time and phase.
    factors = np.array([1+2j, -.3j])[:, None, None]
    history = {axis: factors*value for axis, value in info["interior_power"].items()}
    complex_drop = interior_contact_temperature_jumps(dx, dy, history, **contact)
    for key in drop:
        np.testing.assert_allclose(complex_drop[key], factors*drop[key], atol=0., rtol=1e-14)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("cut", [0, 1])
@pytest.mark.parametrize("direction", [-1., 1.])
def test_three_layers_with_one_insulated_face(axis, cut, direction, record_property):
    from tensorfvm.cht.energy import interior_contact_temperature_jumps

    widths = np.array([.25, .5, .25])
    strips = np.array([.125, .375])
    dx, dy = widths, strips
    k = np.tile([2., .5, 4.], (2, 1))
    resistance = np.full((2, 2), .25)
    resistance[:, cut] = np.inf
    exact = np.where(np.arange(3) <= cut, 300.+direction, 300.)
    walls = ("west", "east")
    if axis == "y":
        dx, dy, k, resistance = dy, dx, k.T, resistance.T
        walls = ("south", "north")
    bc = {s: dict(type="dirichlet", values=t) for s, t in zip(walls, (300.+direction, 300.))}
    contact = {f"contact_resistance_{axis}": resistance}
    field, info = solve_steady_energy(dx, dy, k, np.zeros((len(dy), len(dx)+1)),
                                      np.zeros((len(dy)+1, len(dx))), bc, **contact,
                                      return_interior_power=True, return_interior_traces=True)
    power = info["interior_power"]
    with pytest.raises(ValueError, match="need interior_traces"):
        interior_contact_temperature_jumps(dx, dy, power, **contact)
    drop = interior_contact_temperature_jumps(dx, dy, power, interior_traces=info["interior_traces"], **contact)
    normal_power = power[axis] if axis == "x" else power[axis].T
    np.testing.assert_array_equal(normal_power[:, cut], 0.)
    jump = drop[axis] if axis == "x" else drop[axis].T
    field_error = np.max(abs((field if axis == "x" else field.T)-exact))
    jump_error = np.max(abs(jump + np.diff(exact)))
    flux_error = np.max(abs(normal_power / strips[:, None]))
    for name, error in (("field_error_K", field_error), ("jump_error_K", jump_error),
                        ("flux_error_W_m2", flux_error)):
        record_property(name, float(error))
        assert error < 2e-11
