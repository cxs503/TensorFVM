import pytest
import torch

from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


@pytest.mark.parametrize("model", ["rt0_subcells2", "rt0_capillary", "rt0_matched_capillary"])
def test_units_preserve_the_first_physical_step(model):
    si = make_hysing_rt0_solver(1, 8, formulation=model)
    units = HysingUnitScales(.5, .5, 1024.)
    scaled = make_hysing_rt0_solver(1, 8, formulation=model, unit_scales=units)
    dt = min(si.stable_time_step(), scaled.stable_time_step())
    si.step(dt)
    scaled.step(dt*units.velocity_m_s/units.length_m)
    torch.testing.assert_close(scaled.alpha, si.alpha, rtol=0., atol=1e-13)
    torch.testing.assert_close(scaled.v*units.velocity_m_s, si.v, rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(scaled.p*units.density_kg_m3*units.velocity_m_s**2, si.p, rtol=1e-11, atol=1e-9)


def test_formulation_options_are_checked():
    with pytest.raises(ValueError, match="unknown"):
        make_hysing_rt0_solver(1, 8, formulation="missing")
    with pytest.raises(ValueError, match="require rt0_specific_clock"):
        make_hysing_rt0_solver(2, 8, formulation="rt0_subcells2", canonical_material_units=True)


@pytest.mark.parametrize("case", [1, 2])
def test_specific_pressure_can_share_transport_normals_in_canonical_units(case):
    options = dict(formulation="rt0_matched_specific_clock", canonical_material_units=True)
    si = make_hysing_rt0_solver(case, 8, **options)
    scaled = make_hysing_rt0_solver(case, 8, unit_scales=HysingUnitScales(1., 1., 999.), **options)
    assert si.match_transport_normal
    for _ in range(3):
        si.step(si.stable_time_step())
        scaled.step(scaled.stable_time_step())
    assert si.time == scaled.time
    for key in ("u","v","alpha"):
        torch.testing.assert_close(getattr(si,key), getattr(scaled,key), rtol=0., atol=0.)
    torch.testing.assert_close(si.p, 999.*scaled.p, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("model", ["rt0_specific_clock", "rt0_matched_specific_clock"])
def test_refined_implicit_pressure_keeps_the_transport_grid_and_density_units(model):
    options = dict(formulation=model, canonical_material_units=True, pressure_refinement=2)
    si = make_hysing_rt0_solver(2, 8, **options)
    scaled = make_hysing_rt0_solver(2, 8, unit_scales=HysingUnitScales(1., 1., 999.), **options)
    assert si.refinement == scaled.refinement == 2
    assert si.alpha.shape == (32, 16)
    for _ in range(3):
        si.step(si.stable_time_step())
        scaled.step(scaled.stable_time_step())
    assert si.time == scaled.time
    for key in ("alpha", "u", "v"):
        torch.testing.assert_close(getattr(si, key), getattr(scaled, key), atol=0., rtol=0.)
    torch.testing.assert_close(si.p, 999.*scaled.p, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("refinement", [True, 0, 1.5])
def test_pressure_refinement_is_checked_before_stepping(refinement):
    with pytest.raises(ValueError, match="positive integer"):
        make_hysing_rt0_solver(1, 8, pressure_refinement=refinement)


def test_named_two_subcell_formulation_requires_its_declared_grid():
    with pytest.raises(ValueError, match="requires pressure refinement 2"):
        make_hysing_rt0_solver(1, 8, formulation="rt0_subcells2", pressure_refinement=1)


@pytest.mark.parametrize("refinement", [1, 2])
@pytest.mark.parametrize("fourth_order", [False, True])
@pytest.mark.parametrize("smooth_jump", [False, True])
def test_interface_traction_reproduces_laplace_jump_in_physical_units(refinement, fourth_order, smooth_jump):
    from dataclasses import replace
    options = dict(formulation="rt0_matched_specific_jump", canonical_material_units=True, fourth_order_jump=fourth_order, smooth_jump=smooth_jump,
                   pressure_refinement=refinement)
    si = make_hysing_rt0_solver(2, 8, **options)
    units = HysingUnitScales(.5, .25, 999.)
    other = make_hysing_rt0_solver(2, 8, unit_scales=units, **options)
    for solver in (si, other):
        solver.tp = replace(solver.tp, gravity=0.)
    for _ in range(3):
        si.step(.00025)
        other.step(.00025 * units.velocity_m_s / units.length_m)
    torch.testing.assert_close(si.p, other.p * units.density_kg_m3 * units.velocity_m_s**2,
                               rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(si.v, other.v * units.velocity_m_s, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(si.alpha, other.alpha, rtol=0., atol=1e-13)
    jump = si.p[si.alpha < 1e-10].mean() - si.p[si.alpha > 1.-1e-10].mean()
    assert abs(float(jump) - 1.96 / .25) < .05 * (1.96 / .25)
    si.props.surface_tension = False
    si._csf_face_forces()
    assert si._rt0_jump is None and si._rt0_face_force is None


@pytest.mark.parametrize("option", ["fourth_order_jump", "smooth_jump"])
def test_jump_curvature_options_require_interface_traction(option):
    with pytest.raises(ValueError, match="requires rt0_matched_specific_jump"):
        make_hysing_rt0_solver(2, 8, **{option: True})


@pytest.mark.parametrize("curvature", ["height_circular", "height_circular_extended"])
def test_curved_face_force_uses_physical_units(curvature):
    options = dict(formulation="rt0_capillary", face_curvature=curvature)
    scales = HysingUnitScales(.5, .25, 1024.)
    si = make_hysing_rt0_solver(2, 8, **options)
    scaled = make_hysing_rt0_solver(2, 8, unit_scales=scales, **options)
    assert si.tp.csf_curvature == scaled.tp.csf_curvature == curvature
    dt = min(si.stable_time_step(), scaled.stable_time_step()*scales.length_m/scales.velocity_m_s)
    si.step(dt)
    scaled.step(dt*scales.velocity_m_s/scales.length_m)
    for key in ("u", "v"):
        torch.testing.assert_close(getattr(scaled, key)*scales.velocity_m_s, getattr(si, key),
                                   atol=1.e-12, rtol=1.e-10)
    torch.testing.assert_close(scaled.p*scales.density_kg_m3*scales.velocity_m_s**2,
                               si.p, atol=1.e-9, rtol=1.e-10)


def test_interface_pressure_jump_rejects_unused_face_curvature():
    with pytest.raises(ValueError, match="face curvature"):
        make_hysing_rt0_solver(2, 8, formulation="rt0_matched_specific_jump",
                               face_curvature="height_circular")


def test_canonical_explicit_capillary_restores_public_units_and_mutable_tension(monkeypatch):
    units = HysingUnitScales(.5, .25, 997.)
    options = dict(formulation="rt0_capillary", canonical_material_units=True,
                   face_curvature="height_circular_extended")
    si = make_hysing_rt0_solver(2, 8, **options)
    converted = make_hysing_rt0_solver(2, 8, unit_scales=units, **options)
    original = converted.props
    for solver in (si, converted):
        solver.props.surface_tension = False
    for _ in range(4):
        dt = si.stable_time_step()
        assert converted.stable_time_step() == dt * units.velocity_m_s / units.length_m
        si.step(dt)
        converted.step(converted.stable_time_step())
        assert converted.props is original and converted._rt0_face_force is None
        torch.testing.assert_close(si.u, converted.u * units.velocity_m_s, atol=0, rtol=0)
        torch.testing.assert_close(si.v, converted.v * units.velocity_m_s, atol=0, rtol=0)
        torch.testing.assert_close(si.p, converted.p * units.density_kg_m3 * units.velocity_m_s**2)
        torch.testing.assert_close(converted.rho_field, original.density(converted.alpha))
        torch.testing.assert_close(converted.mu_field, original.viscosity(converted.alpha))
    previous = (converted.alpha, converted.p, converted.rho_field, converted.time)
    def fail(*args, **kwargs):
        raise RuntimeError("injected projection failure")
    monkeypatch.setattr(converted, "projection", fail)
    with pytest.raises(RuntimeError, match="injected projection failure"):
        converted.step(converted.stable_time_step())
    assert converted.props is original
    assert all(a is b for a, b in zip(previous[:3], (converted.alpha, converted.p, converted.rho_field)))
    assert converted.time == previous[3]
