import numpy as np
import pytest
import torch

from scripts.verify_hysing_cut_link_projection import plic_links, projection
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import pressure_link_liquid_fractions


@pytest.mark.parametrize("width",[0., .5, 1.])
def test_geometric_projection_agrees_with_independent_matrix_and_rolls_back(width, monkeypatch):
    s = make_hysing_solver(2, 12, "plic", exact_disc=True, material_momentum=True,
                           surface_tension=False, pressure_link_width=width)
    if width == 0.:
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
def test_hydrostatic_projection_uses_same_face_weight(pressure_form):
    s = make_hysing_solver(2,8,"plic",surface_tension=False,
                           pressure_link_width=1.)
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
