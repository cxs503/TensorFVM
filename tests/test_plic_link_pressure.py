import numpy as np
import pytest
import torch

from scripts.verify_hysing_cut_link_projection import plic_links, projection
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import pressure_link_liquid_fractions, pressure_strip_face_densities


@pytest.mark.parametrize("width",[0., .5, 1.])
@pytest.mark.parametrize("parallel",[False,True])
def test_geometric_projection_agrees_with_independent_matrix_and_rolls_back(width, parallel, monkeypatch):
    s = make_hysing_solver(2, 12, "plic", exact_disc=True, material_momentum=True,
                           surface_tension=False, pressure_link_width=width, pressure_parallel_paths=parallel)
    if parallel:
        f = [(m.numpy()-1.)/999. for m in s._projection_face_densities()]
    elif width == 0.:
        f = plic_links(s.alpha)
    else:
        f = [t.numpy() for t in pressure_link_liquid_fractions(s.alpha,width=width)]
    target = projection(f,1000.,1.,s.dx,.98)
    dt = 1e-5
    s.step(dt)
    for v,expected in zip((s.u,s.v),target):
        np.testing.assert_allclose(v.numpy()/dt,expected,rtol=1e-6,atol=1e-7)
    before = tuple(t.clone() for t in s._link_densities)
    def fail(*args):
        raise RuntimeError("forced pressure failure")
    monkeypatch.setattr(s,"_projection_pressure",fail)
    with pytest.raises(RuntimeError,match="forced pressure failure"):
        s.step(dt)
    for actual,old in zip(s._link_densities,before):
        torch.testing.assert_close(actual,old,atol=0.,rtol=0.)


@pytest.mark.parametrize("pressure_form",["total","reduced"])
@pytest.mark.parametrize("parallel",[False,True])
def test_hydrostatic_projection_uses_same_face_weight(pressure_form, parallel):
    s = make_hysing_solver(2,8,"plic",surface_tension=False,
                           pressure_link_width=1., pressure_parallel_paths=parallel)
    s.tp.pressure_form=pressure_form
    liquid=torch.zeros_like(s.alpha)
    liquid[:10]=1
    liquid[10]=.8
    s.set_alpha(liquid)
    s.initialize_hydrostatic_pressure(discrete=True)
    s.step(1e-4)
    assert max(s.u.abs().max(),s.v.abs().max()) < 1e-13


def test_dual_area_integrates_both_half_cells():
    liquid=torch.zeros((9,11),dtype=torch.float64)
    liquid[:3]=1.
    liquid[3]=.8
    x,y=pressure_link_liquid_fractions(liquid,width=1.)
    np.testing.assert_allclose(x[:,5],[1,1,1,.8,0,0,0,0,0],atol=5e-14)
    np.testing.assert_allclose(y[:,5],[1,1,1,.3,0,0,0,0],atol=5e-14)

def test_parallel_pressure_paths_match_layered_response_and_oblique_line_quadrature():
    from scripts.verify_parallel_pressure_paths import measure
    result = measure()
    for row in result["layered"]:
        assert row["computed_tangent"] == pytest.approx(row["analytic_tangent"], rel=1e-13)
        assert row["computed_normal"] == pytest.approx(row["analytic_normal"], rel=1e-13)
    assert max(row["max_relative_density_error"] for row in result["oblique"]) < 1e-12


@pytest.mark.parametrize("width",[0., .4, 1.])
def test_parallel_strip_has_the_expected_pure_and_equal_density_limits(width):
    liquid = torch.ones((4,6), dtype=torch.float64)
    for fraction, expected in ((liquid,1000.), (1.-liquid,1.)):
        for face in pressure_strip_face_densities(fraction,1000.,1.,width=width):
            torch.testing.assert_close(face, torch.full_like(face,expected))
    alpha = torch.rand((4,6), generator=torch.Generator().manual_seed(28), dtype=torch.float64)
    for face in pressure_strip_face_densities(alpha,5.,5.,width=width):
        torch.testing.assert_close(face, torch.full_like(face,5.))


def test_equivalent_strip_mass_survives_a_subnormal_density_unit():
    from scripts.verify_pressure_path_density_units import measure
    rows = measure()
    assert all(row["finite_positive"] for row in rows)
    assert max(row["relative_error"] for row in rows) <= 4e-16


def test_scaling_does_not_erase_a_representable_pure_low_density_phase():
    alpha = torch.zeros((4,5),dtype=torch.float64)
    for face in pressure_strip_face_densities(alpha,1e200,1e-200,width=1.):
        torch.testing.assert_close(face,torch.full_like(face,1e-200),rtol=2e-15,atol=0.)
