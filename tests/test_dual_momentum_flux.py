import pytest
import torch

from tensorfvm.two_phase_solver import _limit_dual_momentum_flux


@pytest.mark.parametrize("speed", [-1., 1.])
def test_flux_corrected_dual_advection_converges_to_translated_pulse(speed):
    from scripts.verify_dual_momentum_advection import translate

    coarse, fine = (translate(n, speed, True) for n in (40, 80))
    assert fine["l1"] < .4*coarse["l1"]
    assert fine["l1"] < .2*translate(80, speed, False)["l1"]
    assert fine["min_velocity"] >= -1.e-14
    assert fine["max_velocity"] <= fine["initial_max_velocity"] + 1.e-14
    assert abs(fine["momentum_drift"]) < 1.e-14


@pytest.mark.parametrize("axis", [0, 1])
def test_shared_correction_respects_mass_weighted_bounds(axis):
    generator = torch.Generator().manual_seed(72)
    velocity = torch.randn((17, 23), dtype=torch.float64, generator=generator)
    mass = torch.linspace(1., 1000., velocity.numel(), dtype=velocity.dtype).reshape_as(velocity)
    left = velocity.roll(1, axis)
    right = velocity.roll(-1, axis)
    donor = .5*velocity + .25*(left+right)
    shape = list(mass.shape)
    shape[axis] += 1
    flux = 250.*torch.randn(shape, dtype=mass.dtype, generator=generator)
    correction = _limit_dual_momentum_flux(velocity, donor, mass, flux, axis)
    updated = donor + correction
    assert abs(float((mass*correction).sum())) < 1.e-11
    assert torch.all(updated >= velocity.minimum(left).minimum(right)-1.e-13)
    assert torch.all(updated <= velocity.maximum(left).maximum(right)+1.e-13)


def test_flux_corrected_capillary_wave_preserves_resolved_energy_and_frequency():
    pytest.importorskip("pyamg")
    from scripts.verify_capillary_mode_signal import measure

    wave = measure(20, 240, 0., .074, 3., inviscid=True, sealed_lid=True, vof_scheme="plic",
                   momentum_transport="plic_fct", pressure_preconditioner="amg",
                   curvature="graph_height", right_angle_sidewalls=True)
    energy = wave["energy_history"]
    assert .88 < energy[-1]["total_J_m"]/energy[0]["total_J_m"] < 1.02
    assert abs(wave["relative_frequency_error"]) < .05
    assert wave["max_sampled_relative_liquid_area_drift"] < 1.e-10


def test_net_correction_preserves_an_opposed_exchange_at_a_jump():
    old = torch.tensor([[0., 0., 1., 1., 0., 0.]], dtype=torch.float64)
    # Mass 0.4 travels east and 0.1 west with equal cell densities.
    left, right = old.roll(1, 1), old.roll(-1, 1)
    donor = old + .4*(left-old) + .1*(right-old)
    exchange = .1*(left + right - 2.*old)
    net_flux = old.new_full((1, old.shape[1]+1), .3)
    mass = torch.ones_like(old)
    corrected = _limit_dual_momentum_flux(old, donor, mass, net_flux, 1, exchange)
    torch.testing.assert_close(corrected, torch.zeros_like(old), atol=1.e-16, rtol=0.)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_reconstructed_affine_streams_reduce_the_one_step_sine_error(axis):
    from scripts.verify_plic_counterflow_momentum import measure

    options = dict(flux_corrected=True, linear_face_flux=True, smooth=True, n=64)
    donor = measure(1., axis, True, **options)
    limited = measure(1., axis, True, reconstruct_counterflow=True, **options)
    assert limited["directional"]["rms_velocity_error_m_s"] < .17*donor["directional"]["rms_velocity_error_m_s"]
    assert limited["directional"]["minimum_m_s"] >= .1
    assert limited["directional"]["maximum_m_s"] <= .9


@pytest.mark.parametrize("axis", ["x", "y"])
def test_swept_centroids_resolve_affine_streams_at_density_contrast(axis):
    from scripts.verify_plic_counterflow_momentum import measure

    options = dict(flux_corrected=True, linear_face_flux=True, reconstruct_counterflow=True)
    jump = measure(1000., axis, False, swept_mass_centroids=True, **options)
    assert jump["directional"]["max_velocity_error_m_s"] < 1.e-14
    assert abs(jump["directional"]["relative_momentum_drift"]) < 1.e-14
    for density in (1.,1000.):
        wave = measure(density, axis, True, smooth=True, n=64, swept_mass_centroids=True, **options)
        assert wave["directional"]["rms_velocity_error_m_s"] < 1.9e-5


def test_unsplit_limiter_transposes_and_conserves_with_changing_density():
    from tensorfvm.two_phase_solver import dual_donor_increment

    generator = torch.Generator().manual_seed(1517)
    def draw(shape):
        return torch.rand(shape, dtype=torch.float64, generator=generator)

    old = 1. + 999. * draw((7, 12))
    # The integrated mass transfers stay below the available donor mass.
    mx, my = .1 * (draw((7, 13)) - .5), .1 * (draw((8, 12)) - .5)
    new = old - mx.diff(dim=1) - my.diff(dim=0)
    dual = .5 * (new[:, :-1] + new[:, 1:])
    field = draw(mx.shape)
    baseline = dual_donor_increment(field, 1, mx, my, dual)
    change = dual_donor_increment(field, 1, mx, my, dual, multidimensional=True)
    transposed = dual_donor_increment(field.T, 0, my.T, mx.T, dual.T, multidimensional=True)
    torch.testing.assert_close(transposed.T, change, rtol=1.e-13, atol=1.e-15)
    assert abs(((change - baseline) * dual).sum().item()) < 1.e-13
    assert (change - baseline).abs().max() > 1.e-6
    updated = field[:, 1:-1] + change
    assert updated.min() >= field.min()
    assert updated.max() <= field.max()


def test_overdrawn_donors_propagate_incoming_momentum_conservatively():
    from tensorfvm.two_phase_solver import _throughflow_donor_increment

    # Three cells of unit mass. Two units traverse each interior face.
    # End the step with masses (1, 1, 1) using equal boundary fluxes.
    u = torch.tensor([[0., .25, 1.]], dtype=torch.float64)
    q = torch.full((1, 4), 2., dtype=u.dtype)
    no_y = torch.zeros((2, 3), dtype=u.dtype)
    inflow = torch.tensor([[1., 0., .25]], dtype=u.dtype)
    delta = _throughflow_donor_increment(torch.ones_like(u), q[:, :-1]*(inflow-u),
                                         q, 0*q, no_y, no_y)
    # Each cell exports half old and half incoming. Its retained momentum
    # equals the incoming velocity. The final exported speed is 0.6875.
    torch.testing.assert_close(u+delta, torch.tensor([[1., .5, .375]], dtype=u.dtype))
    assert float(delta.sum()) == pytest.approx(2.*(1.-.6875))


@pytest.mark.parametrize("component,angle", [(0, -42.), (1, 31.)])
def test_bounded_fct_preserves_moving_contact_range(component, angle):
    from scripts.verify_dual_moving_contact import run

    measurement = run(24, angle, 1000., component)
    assert measurement["max_gas_balance_residual"] < 1.e-12
    control = measurement["methods"]["unsplit_fct"]
    corrected = measurement["methods"]["bounded_fct"]
    assert control["minimum_over_run"] < -1.e-4
    assert corrected["minimum_over_run"] >= -1.e-14
    assert corrected["maximum_over_run"] <= 1.+1.e-14
    assert corrected["relative_momentum_l1"] < control["relative_momentum_l1"]


@pytest.mark.parametrize("directional", [False, True])
def test_bounded_plic_momentum_steps_in_sealed_solver(directional):
    from tensorfvm.twophase_gap import make_hysing_solver

    solver = make_hysing_solver(2, 8, "plic", bound_throughflow=True,
                                half_face_velocities=directional, directional_momentum=directional)
    assert solver.tp.momentum_advection_scheme == "plic_bounded_fct"
    psi = torch.zeros((solver.ny+1, solver.nx+1), dtype=solver.u.dtype)
    psi[solver.ny//4, solver.nx//4] = .008
    solver.u = psi.diff(dim=0)/solver.dy
    solver.v = -psi.diff(dim=1)/solver.dx
    mass = solver.alpha.sum()
    for _ in range(3):
        solver.step(.001)
    assert solver.time == pytest.approx(.003)
    torch.testing.assert_close(mass, solver.alpha.sum())
    assert torch.isfinite(solver.u).all() and torch.isfinite(solver.v).all()


def test_fitted_phase_velocities_retain_momentum_and_observed_bounds():
    from tensorfvm.material_momentum import phase_velocities

    fractions = torch.tensor([[.0, .1, .35, .65, 1.],
                              [.0, .15, .47, .79, 1.]], dtype=torch.float64)
    for gas, liquid in ((-.6, .9), (.75, -.3)):
        mixed = fractions*gas + (1.-fractions)*liquid
        g, l = phase_velocities(mixed, fractions)
        torch.testing.assert_close(g*fractions + l*(1.-fractions), mixed)
        torch.testing.assert_close(g[fractions>0.], torch.full_like(g[fractions>0.], gas))
        torch.testing.assert_close(l[fractions<1.], torch.full_like(l[fractions<1.], liquid))
    values = fractions.sin() + fractions.roll(1, dims=1)
    g, l = phase_velocities(values, fractions)
    for material in (g, l):
        assert material.min() >= values.min()-1.e-14
        assert material.max() <= values.max()+1.e-14
    torch.testing.assert_close(g*fractions + l*(1.-fractions), values)


@pytest.mark.parametrize("component,angle", [(0, -42.), (1, 31.)])
def test_fitted_material_momentum_advects_jump_and_within_phase_gradient(component, angle):
    from scripts.verify_dual_moving_contact import run

    jump = run(24, angle, 1000., component)["methods"]["material"]
    assert jump["relative_momentum_l1"] < 1.e-10
    coarse = run(24, angle, 1000., component, linear=True)["methods"]
    fine = run(48, angle, 1000., component, linear=True)["methods"]
    assert fine["material"]["relative_momentum_l1"] < coarse["material"]["relative_momentum_l1"]
    assert fine["material"]["relative_momentum_l1"] < .2 * fine["bounded_fct"]["relative_momentum_l1"]


@pytest.mark.parametrize("directional", [False, True])
def test_material_momentum_steps_through_plic_solver(directional):
    from tensorfvm.twophase_gap import make_hysing_solver

    solver = make_hysing_solver(2, 8, "plic", material_momentum=True,
                                half_face_velocities=directional, directional_momentum=directional)
    alpha = solver.alpha.clone()
    psi = torch.zeros((solver.ny+1,solver.nx+1), dtype=solver.u.dtype)
    psi[solver.ny//4,solver.nx//4]=.005
    solver.u = psi.diff(dim=0)/solver.dy
    solver.v = -psi.diff(dim=1)/solver.dx
    solver.step(.001)
    torch.testing.assert_close(solver.plic_flux_ledger["old_gas_fraction"], 1.-alpha)
    torch.testing.assert_close(solver.alpha.sum(), alpha.sum())
    assert torch.isfinite(solver.u).all() and torch.isfinite(solver.v).all()


@pytest.mark.parametrize("axis", [0, 1])
def test_periodic_material_contact_preserves_phase_velocities_across_the_seam(axis):
    from scripts.verify_shear_material_contact import run

    result = run(16,axis,1000.,opposed=True)
    for row in result["components"]:
        assert row["periodic_linf_m_s"] < 5.e-12
    assert result["max_fraction_error"] < 1.e-12


def test_regularized_material_fit_slip_and_mass_weighted_momentum():
    from tensorfvm.material_momentum import phase_velocities

    fraction = torch.tensor([[0., .25, .5, .75, 1.]], dtype=torch.float64)
    mixture = 2*fraction-1
    floor = .125
    gas, liquid = phase_velocities(mixture, fraction, fraction_rms_floor=floor)
    assert (gas-liquid)[0, 2].item() == pytest.approx(2.)
    nonlinear = torch.tensor([[-2., -.5, 0., .75, 2.]], dtype=torch.float64)
    adjusted = phase_velocities(nonlinear, fraction, fraction_rms_floor=floor)
    # Three neighbours on each side contribute to the centre stencil.
    variation = 6 * .25**2
    covariance = 3 * .25 * (.5 + .75)
    speed_variation = 3 * (.5**2 + .75**2)
    residual = 1. - covariance**2 / (variation * speed_variation)
    expected = covariance / (variation + 8*floor**2*residual)
    assert (adjusted[0]-adjusted[1])[0, 2].item() == pytest.approx(expected)
    torch.testing.assert_close(fraction*adjusted[0]+(1-fraction)*adjusted[1], nonlinear)
    torch.testing.assert_close(fraction*gas+(1-fraction)*liquid, mixture)
    for value in (gas, liquid):
        assert value.min() >= -1 and value.max() <= 1
    for invalid in (-.1, float("nan"), 1.1):
        with pytest.raises(ValueError):
            phase_velocities(mixture, fraction, fraction_rms_floor=invalid)


@pytest.mark.parametrize("dtype, base", [(torch.float32, 2.**52), (torch.float64, 2.**120)])
@pytest.mark.parametrize("floor", [0., .125])
def test_phase_velocity_bound_preserves_units_for_an_affine_contact(dtype, base, floor):
    from tensorfvm.material_momentum import phase_velocities

    fraction = torch.tensor([[0., .25, .5, .75, 1.]], dtype=dtype)
    mixture = (fraction-.25)/base
    gas, liquid = phase_velocities(mixture, fraction, fraction_rms_floor=floor)
    torch.testing.assert_close(gas*base, torch.full_like(gas, .75))
    torch.testing.assert_close(liquid*base, torch.full_like(liquid, -.25))


def test_uniform_layers_preserve_bulk_velocity_with_relative_material_momentum():
    from scripts.verify_uniform_material_transport import measure
    assert all(row["relative_max_error"] == 0. for row in measure())


@pytest.mark.parametrize("pattern", ["smooth", "piecewise"])
@pytest.mark.parametrize("slip", [0., .12])
def test_background_fit_separates_identifiable_common_velocity_gradients(pattern, slip):
    from scripts.verify_material_background_patch import measure

    result = measure(pattern, slip, .7, 0., affine_background=True)
    assert result["identifiable_faces"] > 300
    assert result["solver_max_phase_error_m_s"] < 1.e-12
    assert result["mixture_closure_max_m_s"] < 1.e-15


def test_affine_background_uses_original_fit_on_rank_deficient_patch():
    from tensorfvm.material_momentum import phase_velocities

    fraction = torch.linspace(.25, .75, 9, dtype=torch.float64).expand(8,9)
    velocity = torch.sin(3*fraction)
    original = phase_velocities(velocity, fraction)
    fitted = phase_velocities(velocity, fraction, affine_background=True)
    for expected, actual in zip(original, fitted):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("floor", [0., .03])
def test_background_slip_gradient_matches_a_directional_difference(floor):
    from tensorfvm.material_momentum import phase_velocities

    rng = torch.Generator().manual_seed(25)
    velocity = torch.rand((5,6), generator=rng, dtype=torch.float64, requires_grad=True)
    fraction = (.2 + .6*torch.rand((5,6), generator=rng, dtype=torch.float64)).requires_grad_()

    def phase_sample(v, f):
        gas, liquid = phase_velocities(v, f, affine_background=True, fraction_rms_floor=floor)
        return gas[2,2] + .4*liquid[2,2]

    assert torch.autograd.gradcheck(phase_sample, (velocity, fraction), fast_mode=True)
