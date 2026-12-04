import pytest

pytest.importorskip("scipy.sparse")

from scripts.verify_hysing_canonical_material_units import run


@pytest.mark.parametrize(('case', 'length', 'speed', 'planar'), [(1, .5, .7, False), (2, 1., 1., True)])
@pytest.mark.parametrize('method', ['youngs', 'lvira'])
def test_specific_coefficients_keep_the_same_trajectory_after_density_conversion(case, length, speed, planar, method):
    result = run(case, 8, length, speed, 999., .025, planar, True, transport_reconstruction=method)
    peak = result['peak_step_index_difference']
    assert peak['time_s'] == peak['fraction'] == peak['velocity_m_s'] == 0.
    assert peak['pressure_pa'] < 1e-10
    assert len(set(result['clocks_sha256'])) == len(set(result['final_fraction_sha256'])) == 1


@pytest.mark.parametrize("iterations", [0, 4])
def test_si_step_estimator_preserves_public_state_and_honours_edited_materials(iterations):
    import torch
    from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
    from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales

    base = HysingUnitScales(.37, .43, 823.)
    options = dict(formulation="rt0_capillary", canonical_material_units=True,
                   viscous_bound_iterations=iterations, si_step_estimator=True)
    physical = make_hysing_rt0_solver(2,8,**options)
    changed = make_hysing_rt0_solver(2,8,unit_scales=base,**options)
    for model, units in ((physical, HysingUnitScales(1.,1.,1.)), (changed, base)):
        model.set_alpha(physical.alpha.clone())
        model.props.mu_gas = .37 / (units.length_m * units.velocity_m_s * units.density_kg_m3)
        model.props.sigma = 1.2 / (units.length_m * units.velocity_m_s**2 * units.density_kg_m3)
        model.u[:,1:-1] = .82 / units.velocity_m_s
    velocity = changed.u.clone()
    original = changed.tp, changed.props, changed.dx, changed.dy, changed.tp.gravity
    dt = changed.stable_time_step() * base.length_m / base.velocity_m_s
    assert dt == pytest.approx(physical.stable_time_step(), rel=2e-14)
    assert (changed.tp, changed.props, changed.dx, changed.dy, changed.tp.gravity) == original
    assert torch.equal(changed.u, velocity)


def test_si_step_estimator_requires_canonical_explicit_configuration():
    from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver

    with pytest.raises(ValueError, match="SI step estimation"):
        make_hysing_rt0_solver(2,8,formulation="rt0_capillary",si_step_estimator=True)
