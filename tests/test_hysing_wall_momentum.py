"""Manufactured controls for tangential momentum on the Hysing rectangle."""
import math

import pytest
import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def sealed_solver(n, **kwargs):
    config = TwoPhaseConfig(enabled=True, sealed_pressure_gauge=True, hysing_walls=True,
                            top_atmosphere=False, rho_liquid=1., rho_gas=1.,
                            mu_liquid=1., mu_gas=1., **kwargs)
    return TwoPhaseSolver(GridConfig(nx=n, ny=2*n, length=1., height=2.), config)


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("free_slip_lids", [False, True])
def test_wall_diffusion_modes(n, monkeypatch, free_slip_lids):
    s = sealed_solver(n, free_slip_lids=free_slip_lids)
    y = (torch.arange(s.ny, dtype=s.u.dtype) + 0.5) * s.dy
    x = (torch.arange(s.nx, dtype=s.u.dtype) + 0.5) * s.dx
    # Cosine has zero wall derivative, sine has zero wall value.
    lid_mode = torch.cos if free_slip_lids else torch.sin
    s.u[:, 1:-1] = lid_mode(math.pi * y[:, None] / 2.)
    s.v[1:-1, :] = torch.cos(math.pi * x[None, :])
    old_u, old_v = s.u.clone(), s.v.clone()
    dt = 0.1 * s.dx**2
    projection = s._projection_pressure

    def inspect_predictor(u, v, dt):
        for field, old, sample, wave, h in [
                (u, old_u, ([0, -1], n//2), math.pi / 2., s.dy),
                (v, old_v, (n, [0, -1]), math.pi, s.dx)]:
            measured = (field[sample] - old[sample]) / dt
            eigenvalue = -4. * math.sin(0.5 * wave * h)**2 / h**2
            torch.testing.assert_close(measured, eigenvalue * old[sample], atol=2e-12, rtol=0.)
            # Standard second-order consistency bound for the sine symbol.
            error = (measured + wave**2 * old[sample]).abs().max().item()
            assert error <= h**2 * wave**4 / 12. + 2e-12
        return projection(u, v, dt)

    monkeypatch.setattr(s, "_projection_pressure", inspect_predictor)
    s.step(dt)


@pytest.mark.parametrize("scheme", ["upwind", "limited2"])
def test_hydrostatic_column_balances_at_side_faces(scheme):
    s = sealed_solver(12, gravity=0.98, momentum_advection=True, momentum_advection_scheme=scheme)
    y = (torch.arange(s.ny, dtype=s.v.dtype) + 0.5) * s.dy
    s.p[:] = -s.tp.gravity * y[:, None]
    s.step(s.stable_time_step())
    assert max(s.u.abs().max(), s.v.abs().max()).item() < 1e-13


def test_mixed_wall_requires_closed_box():
    with pytest.raises(ValueError, match="sealed_pressure_gauge"):
        TwoPhaseConfig(enabled=True, hysing_walls=True)


@pytest.mark.parametrize("scheme", ["upwind", "limited2"])
def test_side_column_predicts_vertical_acceleration(scheme, monkeypatch):
    s = sealed_solver(12, gravity=0.98, momentum_advection=True, momentum_advection_scheme=scheme)
    # An affine patch has zero Laplacian. At an interior height its exact
    # advective acceleration is v*dv/dy in both wall-adjacent columns.
    y = torch.arange(s.ny + 1, dtype=s.v.dtype) * s.dy
    s.v[1:-1] = y[1:-1, None]
    row = s.ny // 2
    dt = s.stable_time_step()
    projection = s._projection_pressure

    def inspect_predictor(u, v, dt):
        acceleration = (v[row, [0, -1]] - y[row]) / dt
        expected = (-y[row] - s.tp.gravity).expand_as(acceleration)
        torch.testing.assert_close(acceleration, expected, atol=1e-12, rtol=0.)
        return projection(u, v, dt)

    monkeypatch.setattr(s, "_projection_pressure", inspect_predictor)
    s.step(dt)


def test_variable_viscosity_shear_supplies_body_acceleration(monkeypatch):
    grid = GridConfig(nx=16, ny=32, length=1., height=2.)
    cfg = TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True,
                         hysing_walls=True, conservative_viscous_stress=True,
                         mu_liquid=3., mu_gas=1., rho_liquid=1., rho_gas=1.)
    s = TwoPhaseSolver(grid, cfg)
    y = (torch.arange(s.ny, dtype=s.u.dtype) + 0.5) * s.dy
    # Choose the fraction yielding mu=1+y under harmonic viscosity mixing.
    alpha = (1. - 1. / (1. + y)) / (1. - 1./3.)
    s.set_alpha(alpha[:, None].expand_as(s.alpha))
    s.u[:, 1:-1] = y[:, None]
    dt = s.stable_time_step()
    projection = s._projection_pressure

    def inspect_predictor(u, v, dt):
        # div(tau)_x = d(mu * du/dy)/dy = 1 away from wall closures.
        measured = (u[1:-1, 2:-2] - y[1:-1, None]) / dt
        torch.testing.assert_close(measured, torch.ones_like(measured), atol=3e-12, rtol=0.)
        return projection(u, v, dt)

    monkeypatch.setattr(s, "_projection_pressure", inspect_predictor)
    s.step(dt)


@pytest.mark.parametrize(("harmonic", "plic_vertex", "plic_normal", "planar_shear"), [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (False, False, True, False), (True, True, True, False), (True, True, True, True),
])
def test_stress_work_and_stable_step_on_heterogeneous_rectangle(harmonic, plic_vertex, plic_normal, planar_shear):
    cfg = TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True,
                         hysing_walls=True, conservative_viscous_stress=True, harmonic_vertex_viscosity=harmonic,
                         plic_vertex_fraction=plic_vertex, plic_normal_viscosity=plic_normal,
                         planar_shear_viscosity=planar_shear, mu_liquid=4., mu_gas=0.1, rho_liquid=100., rho_gas=1.)
    s = TwoPhaseSolver(GridConfig(nx=5, ny=4, length=1.25 if planar_shear else 2., height=1.), cfg)
    s.set_alpha(torch.rand(s.alpha.shape, generator=torch.Generator().manual_seed(32),
                           dtype=s.alpha.dtype))
    rho = s.rho_field
    mass = torch.cat(((0.5*(rho[:, :-1] + rho[:, 1:])).flatten(),
                      (0.5*(rho[:-1] + rho[1:])).flatten()))
    n_u = s.ny * (s.nx-1)
    columns = []
    for basis in torch.eye(len(mass), dtype=s.alpha.dtype):
        u, v = torch.zeros_like(s.u), torch.zeros_like(s.v)
        u[:, 1:-1] = basis[:n_u].reshape_as(u[:, 1:-1])
        v[1:-1] = basis[n_u:].reshape_as(v[1:-1])
        fu, fv = s._hysing_stress_forces(u, v)
        columns.append(torch.cat((fu.flatten(), fv.flatten())))
    stiffness = torch.stack(columns, dim=1)
    torch.testing.assert_close(stiffness, stiffness.T, atol=1e-12, rtol=0.)
    # In the mass inner product the full-stress diffusion step dissipates
    # kinetic energy for every mode of this independently assembled matrix.
    diffusion = stiffness / (mass.sqrt()[:, None] * mass.sqrt()[None, :])
    eigenvalues = torch.linalg.eigvalsh(diffusion)
    assert eigenvalues.max().item() < 0.
    bound = s._stress_viscous_rate()
    for iterations in (1, 2, 4):
        s.tp.viscous_bound_iterations = iterations
        refined = s._stress_viscous_rate()
        assert -eigenvalues.min().item() <= refined <= bound
        bound = refined
    assert (1. + s.stable_time_step() * eigenvalues).abs().max().item() <= 1.



def test_stress_work_equals_interior_and_wall_dissipation():
    s = sealed_solver(8, conservative_viscous_stress=True)
    gen = torch.Generator().manual_seed(41)
    s.u[:, 1:-1] = torch.randn(s.u[:, 1:-1].shape, dtype=s.u.dtype, generator=gen)
    s.v[1:-1] = torch.randn(s.v[1:-1].shape, dtype=s.v.dtype, generator=gen)
    fu, fv = s._hysing_stress_forces(s.u, s.v)
    work = (s.u[:, 1:-1] * fu).sum() + (s.v[1:-1] * fv).sum()
    normal = 2*((s.u.diff(dim=1)/s.dx).square().sum() + (s.v.diff(dim=0)/s.dy).square().sum())
    shear = s.u[:, 1:-1].diff(dim=0)/s.dy + s.v[1:-1].diff(dim=1)/s.dx
    wall = 2*(s.u[[0, -1], 1:-1]/s.dy).square().sum()
    torch.testing.assert_close(-work, normal + shear.square().sum() + wall, atol=1e-10, rtol=1e-14)


@pytest.mark.parametrize("courant", [-0.25, 0.25])
def test_density_contact_flux_control_matches_translated_momentum(courant):
    from scripts.verify_density_contact import measure

    result = measure(1000., courant, 1)
    assert result["max_volume_fraction_error"] < 1e-14
    assert result["flux_control_max_local_error_over_liquid_momentum"] < 1e-14
    # Mixing velocities and then multiplying by density loses this cross
    # term in each of the two cut cells for the component upwind predictor.
    loss = 2*abs(courant)*(1.-abs(courant))*(1000.-1.)/(8.*1000.)
    assert result["native_relative_total_momentum_error"] == pytest.approx(-loss)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("courant", [-0.25, 0.25])
def test_mass_transport_predictor_preserves_contact_momentum(axis, courant):
    from scripts.verify_density_contact import coupled_predictor

    result = coupled_predictor(1000., courant, axis)
    assert abs(result["relative_total_error"]) < 1e-14
    assert result["max_local_error_over_liquid_momentum"] < 1e-14


def test_failed_mass_projection_can_be_retried(monkeypatch):
    s = sealed_solver(8, vof_scheme="plic", momentum_advection=True,
                      momentum_advection_scheme="plic_mass", gravity=0.98)
    s.alpha.fill_(1.)
    s.alpha[3:6, 3:5] = 0.
    s.set_alpha(s.alpha)
    s.u[:, 1:-1] = 0.05
    old_alpha, old_u = s.alpha.clone(), s.u.clone()
    dt = s.stable_time_step()
    def fail(*args):
        assert not torch.equal(old_alpha, s.alpha)
        raise RuntimeError("injected projection failure")
    with monkeypatch.context() as context:
        context.setattr(s, "_projection_pressure", fail)
        with pytest.raises(RuntimeError, match="injected"):
            s.step(dt)
    assert torch.equal(s.alpha, old_alpha) and torch.equal(s.u, old_u)
    assert s.time == 0. and not s.history and s._plic_sweeps == 0
    assert s.plic_flux_ledger == {}
    s.step(dt)
    assert s.time == dt and s._plic_sweeps == 1


@pytest.mark.parametrize("order", ["xy", "yx"])
@pytest.mark.parametrize("flow", ["diagonal", "vortex"])
@pytest.mark.parametrize("scheme", ["plic_mass", "plic_fct"])
def test_split_dual_packet_preserves_momentum_and_extrema(order, flow, scheme):
    from scripts.verify_density_contact import transported_packet

    packet = transported_packet(order, flow, scheme)
    for component in packet["components"].values():
        assert abs(component["relative_momentum_change"]) < 1e-14
        assert component["minimum"] >= -1e-14
        assert component["maximum"] <= 1. + 1e-14


@pytest.mark.parametrize("ratio", [1., 10., 100.])
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("harmonic", [False, True])
def test_layered_shear_transmits_uniform_traction(ratio, axis, harmonic):
    # Two fluids transmit the same unit shear traction. Piecewise-linear
    # tangential velocity is continuous at the cell-aligned material interface.
    s = sealed_solver(16, conservative_viscous_stress=True, harmonic_vertex_viscosity=harmonic)
    s.tp.mu_liquid = s.props.mu_liquid = ratio
    n, h = (s.nx, s.dx) if axis == "x" else (s.ny, s.dy)
    position = (torch.arange(n, dtype=s.u.dtype) + .5 - n/2) * h
    velocity = torch.where(position > 0, position/ratio, position)
    if axis == "x":
        s.set_alpha((position > 0).expand_as(s.alpha).to(s.alpha))
        s.v[:] = velocity
    else:
        s.set_alpha((position[:, None] > 0).expand_as(s.alpha).to(s.alpha))
        s.u[:] = velocity[:, None]
    fu, fv = s._hysing_stress_forces(s.u, s.v)
    force = fv[s.ny//2-1, :] if axis == "x" else fu[:, s.nx//2-1]
    # Integrate the discrete force from the adjacent pure cell to the interface.
    defect = force[n//2-1].item() * h
    expected = 0. if harmonic else (ratio-1.)**2 / (4.*ratio)
    assert defect == pytest.approx(expected, abs=1e-13)
    assert force[n//2].item() * h == pytest.approx(-expected, abs=1e-13)


def test_harmonic_shear_has_finite_inviscid_limit():
    s = sealed_solver(8, conservative_viscous_stress=True, harmonic_vertex_viscosity=True)
    s.mu_field[:4] = 0.
    vertex, _ = s._stress_viscosities()
    assert torch.all(vertex[:4] == 0.)
    assert torch.all(vertex[4:] == 1.)


def test_mass_step_rejects_unconverged_pressure_and_accepts_rest(monkeypatch):
    s = sealed_solver(8, vof_scheme="plic", momentum_advection=True,
                      momentum_advection_scheme="plic_mass", gravity=0.)
    dt = s.stable_time_step()
    with monkeypatch.context() as context:
        def unfinished(*args):
            s.cg_diagnostics = {"converged": False}
            return torch.zeros_like(s.p)
        context.setattr(s, "_projection_pressure", unfinished)
        with pytest.raises(RuntimeError, match="did not converge"):
            s.step(dt)
    assert s.time == 0. and s._plic_sweeps == 0 and not s.history
    s.step(dt)
    assert s.cg_diagnostics["converged"] and s.cg_diagnostics["iterations"] == 0
    assert s.time == dt


def test_exact_warm_pressure_correction_needs_no_iterations():
    s = sealed_solver(8, warm_start_pressure=True)
    exact = torch.ones_like(s.p)
    exact[:, :s.nx//2] = -1.
    s._last_dp = exact.clone()
    s.u[:, 1:-1] = exact.diff(dim=1) / s.dx
    correction = s._projection_pressure(s.u, s.v, 1.)
    assert torch.equal(correction, exact)
    assert s.cg_diagnostics["rhs_norm"] > 0.
    assert s.cg_diagnostics["converged"] and s.cg_diagnostics["iterations"] == 0


def test_rotated_layered_shear_controls():
    from scripts.verify_layered_shear import measure

    def peak(angle, ratio, offset, harmonic):
        return measure(32, angle, ratio, offset, harmonic)["peak_force_times_h_over_traction"]

    for harmonic in (False, True):
        assert peak(30., 1., .25, harmonic) < 1e-12
    assert peak(0., 100., 0., False) == pytest.approx(24.5025)
    assert peak(0., 100., 0., True) < 1e-12


@pytest.mark.parametrize("offset", [-.375, .25, .49])
def test_reconstructed_vertex_transmits_shifted_layer_traction(offset):
    from scripts.verify_layered_shear import measure

    for angle in (0., 90.):
        r = measure(32, angle, 100., offset, True, plic_vertex=True)
        assert r["peak_force_times_h_over_traction"] < 5.e-12


@pytest.mark.parametrize("angle", [-65., -30., 15., 45., 120.])
def test_oblique_normal_tractions_with_exact_planar_reconstruction(angle):
    from scripts.verify_layered_shear import measure

    control = measure(32, angle, 100., .25, True, True, reconstruction="elvira")
    geometric = measure(32, angle, 100., .25, True, True, plic_normal=True, reconstruction="elvira")
    exact = geometric["max_stress_error_over_traction"]
    assert max(exact["xx"], exact["yy"]) < 5.e-12
    assert exact["xy"] == control["max_stress_error_over_traction"]["xy"]
    assert max(control["max_stress_error_over_traction"][k] for k in ("xx", "yy")) > .1


@pytest.mark.parametrize("angle", [-75., -45., 15., 30., 44.99, 45., 45.01, 65., 105.])
def test_complete_oblique_traction_on_square_cells(angle):
    from scripts.verify_layered_shear import measure

    result = measure(32, angle, 100., .25, True, True,
                     plic_normal=True, reconstruction="elvira", planar_shear=True)
    assert max(result["max_stress_error_over_traction"].values()) < 2.e-11
    assert result["peak_force_times_h_over_traction"] < 2.e-11


def test_planar_viscosity_requires_square_cells():
    cfg = TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True,
                         hysing_walls=True, conservative_viscous_stress=True, harmonic_vertex_viscosity=True,
                         plic_vertex_fraction=True, planar_shear_viscosity=True)
    with pytest.raises(ValueError, match="square cells"):
        TwoPhaseSolver(GridConfig(nx=8, ny=8, length=2., height=1.), cfg)


def test_subcell_fragment_stays_in_known_laplace_equilibrium():
    from scripts.verify_hysing_fragment_equilibrium import run

    result = run(32, .018, .25, "known", .1)
    assert result["max_face_speed_m_s"] < 1.e-12
    assert abs(result["relative_jump_error"]) < 1.e-12
    assert result["relative_fraction_l1"] < 1.e-12


@pytest.mark.parametrize("offset", [0., .25])
@pytest.mark.parametrize("method", ["facet_normal", "height_facet", "component_facet"])
def test_facet_curvature_pressure_on_two_cell_fragment(offset, method):
    from scripts.verify_hysing_fragment_equilibrium import run

    result = run(32, .018233486171018613, offset, method, 1.)
    assert abs(result["relative_jump_error"]) < .03
    assert result["max_face_speed_m_s"] < .00011


def test_downward_face_transfers_use_signed_flux_and_upstream_fraction():
    from scripts.verify_hysing_return_flow import face_transfers

    velocity = torch.tensor([1., -2., -1., 0.])
    gas_flux = torch.tensor([.25, -.4, -.05, 0.])
    donor = torch.tensor([0., .6, .4, 0.])
    expected = torch.tensor([[0., .0625, .03125, 0.], [0., .0375, .0125, 0.],
                             [0., .025, .003125, 0.]])
    torch.testing.assert_close(face_transfers(velocity, gas_flux, donor, .0625, .5, .125), expected)


def test_return_flow_symmetric_decomposition_and_empty_band():
    from scripts.summarize_hysing_return_flow import contributions

    result = contributions([.5, .2, .15], [.25, .08, .07])
    assert result["carrier_m2"] == pytest.approx(-.0725)
    assert result["donor_fraction_m2"] == pytest.approx(-.03)
    assert result["reconstructed_strip_m2"] == pytest.approx(.0225)
    assert result["gas_difference_m2"] == pytest.approx(-.08)
    empty = contributions([0., 0., 0.], [.25, .08, .07])
    assert "carrier_m2" not in empty
    assert empty["gas_difference_m2"] == .07


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_oblique_gas_return_matches_integrated_swept_strip(order):
    from scripts.verify_hysing_return_flow import downward_donor, face_transfers
    from tensorfvm.vof_plic import advect_plic, cut_area

    # At the observation face, gas fills the interval 0 < x < a + slope*y
    # in donor-cell coordinates. Translating to the right before the y sweep
    # increases a by the horizontal Courant displacement.
    n, row, col = 20, 10, 10
    i = torch.arange(n, dtype=torch.float64)
    a, slope = .3, .25
    gas = cut_area(1., -slope, a - (i[None, :] - col) + slope*(i[:, None] - row))
    dx, dy, dt = .5, .25, .1
    cx, cy = .2, .4
    u = torch.full((n, n+1), cx*dx/dt, dtype=gas.dtype)
    v = torch.full((n+1, n), -cy*dy/dt, dtype=gas.dtype)
    ledger = {}
    advect_plic(1.-gas, u, v, dt, dx, dy, order=order, flux_ledger=ledger, reconstruction="elvira")
    donor = downward_donor(gas[row], ledger, row)
    values = face_transfers(v[row], ledger["gas_flux_y"][row], donor, dt, dx, dy)[:, col]
    start = a + (cx if order == "xy" else 0.)
    swept = cy * dx * dy
    expected = [swept, swept*(start + .5*slope), swept*(start + .5*slope*cy)]
    torch.testing.assert_close(values, gas.new_tensor(expected), atol=1.e-13, rtol=0.)


def test_symmetric_donor_strips_account_for_both_orientations():
    from types import SimpleNamespace
    from scripts.verify_hysing_return_flow import DonorBandBudget

    h = 1./32
    alpha = torch.full((64, 32), .7)
    band = DonorBandBudget(SimpleNamespace(alpha=alpha, dx=h, dy=h))
    # Uniform positive-x and negative-y gas fluxes give zero net storage
    # with opposite wall/centre orientations on the left and right strips.
    ledger = dict(gas_flux_x=torch.full((64, 33), .15), gas_flux_y=torch.full((65, 32), -.2),
                  gas_bounds_change=torch.zeros_like(alpha), gas_compression=torch.zeros_like(alpha))
    band.observe(ledger)
    r = band.result(alpha)
    assert abs(r["residual_m2"]) < 1.e-15
    assert r["outgoing_m2"]["lower"] == pytest.approx(8*.2*h*h)
    assert r["incoming_m2"]["upper"] == pytest.approx(8*.2*h*h)
    assert r["incoming_m2"]["wall_side"] == r["outgoing_m2"]["centre_side"] == pytest.approx(4*.15*h*h)
    assert r["outgoing_m2"]["wall_side"] == r["incoming_m2"]["centre_side"] == pytest.approx(4*.15*h*h)
    assert r["incoming_m2"]["lower"] == r["outgoing_m2"]["upper"] == 0.


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("within_face", [False, True])
@pytest.mark.parametrize("ratio", [1., 1000.])
@pytest.mark.parametrize("flux_corrected, linear_face_flux, reconstruct",
                         [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_directional_momentum_matches_analytic_counterflow(axis, within_face, ratio, flux_corrected, linear_face_flux, reconstruct):
    from scripts.verify_plic_counterflow_momentum import measure

    result = measure(ratio, axis, within_face, flux_corrected=flux_corrected, linear_face_flux=linear_face_flux,
                     reconstruct_counterflow=reconstruct)
    assert result["directional"]["max_velocity_error_m_s"] < 1.e-14
    assert abs(result["directional"]["relative_momentum_drift"]) < 1.e-14
    assert result["directional"]["minimum_m_s"] >= 0.
    assert result["directional"]["maximum_m_s"] <= 1.
    expected_loss = (.0625 if linear_face_flux else .125) if within_face else .25/(ratio+1.)
    assert result["net"]["max_velocity_error_m_s"] == pytest.approx(expected_loss)


def test_full_stress_free_slip_lids_have_zero_tangential_traction():
    s = sealed_solver(12, free_slip_lids=True, conservative_viscous_stress=True)
    s.u[:, 1:-1] = 1.
    force, _ = s._hysing_stress_forces(s.u, s.v)
    torch.testing.assert_close(force[:, 5], torch.zeros_like(force[:, 5]))


def test_implicit_viscous_vortex_has_exact_backward_euler_decay():
    from scripts.verify_hysing_implicit_stress import decay

    coarse, fine = decay(16, 2), decay(16, 8)
    assert coarse["dt_s"] > 10*coarse["explicit_stable_step_s"]
    assert coarse["discrete_field_max_error"] < 1.e-9
    assert fine["discrete_field_max_error"] < 1.e-9
    assert fine["maximum_divergence_s_inv"] < 1.e-9
    assert 0. < fine["continuum_relative_error"] < .4*coarse["continuum_relative_error"]


def test_implicit_variable_viscosity_predictor_matches_discrete_dissipation():
    # Build the mass and strain-energy matrices from independent cell/vertex
    # sums on a small rectangular mesh, including the half-cell wall tractions.
    s = TwoPhaseSolver(GridConfig(nx=4, ny=5, length=1., height=1.5),
                       TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True,
                                      hysing_walls=True, conservative_viscous_stress=True,
                                      implicit_viscous_stress=True, harmonic_vertex_viscosity=True,
                                      rho_gas=1., rho_liquid=1000., mu_gas=.1, mu_liquid=10.))
    rng = torch.Generator().manual_seed(137)
    s.set_alpha(torch.rand(s.alpha.shape, dtype=s.alpha.dtype, generator=rng))
    ny, nx = s.alpha.shape
    nu = ny*(nx-1)
    total = nu+(ny-1)*nx
    eye = torch.eye(total, dtype=s.u.dtype)
    u = eye.new_zeros(ny, nx+1, total)
    v = eye.new_zeros(ny+1, nx, total)
    u[:, 1:-1] = eye[:nu].reshape(ny, nx-1, total)
    v[1:-1] = eye[nu:].reshape(ny-1, nx, total)
    mu = s.mu_field
    rho_u = .5*(s.rho_field[:, 1:]+s.rho_field[:, :-1])
    rho_v = .5*(s.rho_field[1:]+s.rho_field[:-1])
    mass = torch.cat((rho_u.flatten(), rho_v.flatten()))
    stiffness = torch.zeros_like(eye)
    for gradient in (u.diff(dim=1)/s.dx, v.diff(dim=0)/s.dy):
        stiffness += torch.einsum("ijk,ij,ijl->kl", gradient, 2*mu, gradient)
    viscosity = 4./(1/mu[:-1, :-1]+1/mu[1:, :-1]+1/mu[:-1, 1:]+1/mu[1:, 1:])
    shear = u.diff(dim=0)[:, 1:-1]/s.dy + v.diff(dim=1)[1:-1]/s.dx
    stiffness += torch.einsum("ijk,ij,ijl->kl", shear, viscosity, shear)
    for j in (0, -1):
        wall = u[j, 1:-1]/s.dy
        stiffness += torch.einsum("ik,i,il->kl", wall, mu[j, :-1]+mu[j, 1:], wall)
    dt = .3
    rhs = torch.randn(total, dtype=mass.dtype, generator=rng)
    exact = torch.linalg.solve(torch.diag(mass)+dt*stiffness, mass*rhs)
    actual_u, actual_v, steps = s._implicit_stress_predictor(u@rhs, v@rhs, rho_u, rho_v, dt)
    assert steps > 0
    torch.testing.assert_close(torch.cat((actual_u[:, 1:-1].flatten(), actual_v[1:-1].flatten())),
                               exact, atol=1.e-9, rtol=1.e-9)


def test_time_centred_viscous_stress_has_second_order_temporal_decay():
    from scripts.verify_hysing_implicit_stress import decay

    coarse, fine = [decay(16, steps, theta=.5) for steps in (4, 8)]
    for result in (coarse, fine):
        assert result["discrete_field_max_error"] < 1.e-9
        assert result["maximum_divergence_s_inv"] < 1.e-9
    ratio = coarse["semidiscrete_relative_error"] / fine["semidiscrete_relative_error"]
    assert 3.95 < ratio < 4.05


@pytest.mark.parametrize("weight,implicit", [(0.49, True), (1.1, True), (.5, False)])
def test_viscous_stress_rejects_incompatible_time_weight(weight, implicit):
    with pytest.raises(ValueError, match="viscous_theta"):
        sealed_solver(8, conservative_viscous_stress=True, implicit_viscous_stress=implicit,
                      viscous_theta=weight)


def test_sdirk2_stress_temporal_order_and_stiff_mode():
    from scripts.verify_hysing_implicit_stress import decay

    coarse, fine = [decay(16, steps, sdirk2=True) for steps in (4, 8)]
    ratio = coarse["semidiscrete_relative_error"] / fine["semidiscrete_relative_error"]
    assert 3.95 < ratio < 4.1
    stiff = decay(32, 1, mode=8, sdirk2=True)
    for result in (coarse, fine, stiff):
        assert result["discrete_field_max_error"] < 1.e-8
        assert result["maximum_divergence_s_inv"] < 1.e-9
    assert -0.15 < stiff["measured_amplitude"] < -0.13


def test_sdirk2_preserves_vortex_balanced_by_steady_body_force(monkeypatch):
    import math
    from scripts.verify_hysing_implicit_stress import decay

    n = 16
    rate = 0.2 * (2 * n * math.sin(math.pi / (2 * n)))**2

    def manufactured_load(solver):
        # During this single step the imposed solenoidal force exactly balances
        # the discrete viscous force on the initial MAC vortex at unit density.
        return rate * solver.u[:, 1:-1], rate * solver.v[1:-1, :]

    monkeypatch.setattr(TwoPhaseSolver, "_csf_face_forces", manufactured_load)
    result = decay(n, 1, sdirk2=True)
    assert abs(result["measured_amplitude"] - 1.) < 1.e-9


@pytest.mark.parametrize("iterations", [-1, True, 1.5])
def test_viscous_bound_iterations_require_nonnegative_integer(iterations):
    with pytest.raises(ValueError, match="viscous_bound_iterations"):
        TwoPhaseConfig(viscous_bound_iterations=iterations)


def test_weighted_viscous_bound_with_inviscid_faces():
    s = sealed_solver(8, conservative_viscous_stress=True, free_slip_lids=True)
    s.props.mu_gas = 0.
    alpha = torch.zeros_like(s.alpha)
    s.tp.viscous_bound_iterations = 4
    s.set_alpha(alpha)
    assert s._stress_viscous_rate() == 0.
    alpha[:4] = 1.
    s.set_alpha(alpha)
    refined = s._stress_viscous_rate()
    s.tp.viscous_bound_iterations = 0
    assert 0. < refined <= s._stress_viscous_rate()


@pytest.mark.parametrize("case", [1, 2])
def test_capillary_shortcut_preserves_step(case, monkeypatch):
    from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver

    solver = make_hysing_rt0_solver(case, 8, formulation="rt0_capillary",
                                    canonical_material_units=True, viscous_bound_iterations=4)
    full_rate = type(solver)._stress_viscous_rate
    solver.step(solver.stable_time_step())
    for safety in (0.01, 0.5, 2.0):
        actual = solver.stable_time_step(capillary_safety=safety)
        with monkeypatch.context() as patch:
            patch.setattr(type(solver), "_stress_viscous_rate", lambda clock, **kwargs: full_rate(clock))
            assert actual == solver.stable_time_step(capillary_safety=safety)
