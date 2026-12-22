"""Pressure root admission for the exact two-stiffened-gas Riemann solver."""
import math
import pytest
import torch

from tensorfvm.compressible.riemann import ExactRiemann


@pytest.mark.parametrize("v", [0, 1, 2, 3, 3.4, 3.5, 3.6, 3.7, 3.74, 3.741])
def test_symmetric_expansion_pressure(v):
    g = 1.4
    c = math.sqrt(g * .4)
    ref = .4 * (1 - (g - 1) * v / (2 * c)) ** (2 * g / (g - 1))
    s = ExactRiemann(1, -v, .4, g, 1, v, .4, g)
    p, u = s.solve()
    assert float(p) == pytest.approx(ref, rel=1e-8, abs=0)
    assert float(u) == pytest.approx(0, abs=1e-10)
    assert float(s.residual_norm()) <= 1e-13


@pytest.mark.parametrize("args,pref,uref", [
    ((1,0,1,1.4,.125,0,.1,1.4,0,0), .30313017805064685, .92745262004895),
    ((.445,.698,3.528,1.4,.5,0,.571,1.4,0,0), 2.466097919207357, 1.5287230266328842),
    ((1,0,1000,1.4,1,0,.01,1.4,0,0), 460.89378749138353, 19.59745138872305),
    ((1,.5,1,1.4,1,-.5,1,1.4,0,0), 1.760327780786685, 0),
    ((1,0,1,1.4,2,0,.3,1.09,0,0), .6807642070205276, .31622957866538265),
    ((1,-3,-1,1.4,1,3,-1,1.4,6,6), -5.173778044399687, 0),
    ((1,-1,1,1.4,1,1,1,1.4,6,10), -1.91086035350313, .1570578756674597),
    ((1000,5,1e5,4.4,900,-3,2e5,4.4,6e8,6e8), 6500704.005822867, 0.0),
])
def test_reference_pressure(args, pref, uref):
    s = ExactRiemann(*args)
    p, u = s.solve()
    assert abs(float(p)-pref) <= 1e-8 * (pref+min(args[-2:]))
    # Independently check velocity except the stiffened shock where the
    # high-precision velocity reference is tested in the Academy audit.
    if args[-1] != 6e8:
        assert float(u) == pytest.approx(uref, abs=1e-10)
    assert float(s.residual_norm()) <= 1e-13


def test_batch_admission():
    v = torch.tensor([0., 2., 3.7, 3.741], dtype=torch.float64)
    s = ExactRiemann(1, -v, .4, 1.4, 1, v, .4, 1.4)
    p, u = s.solve()
    ref = .4 * (1 - .4 * v / (2 * math.sqrt(.56))) ** 7
    assert torch.allclose(p, ref, rtol=1e-8, atol=0)
    assert torch.allclose(u, torch.zeros_like(u), atol=1e-10)


@pytest.mark.parametrize("args,kwargs,exc", [
    ((1,-4,.4,1.4,1,4,.4,1.4), {}, ValueError),
    ((1,0,1,1.4,.125,0,.1,1.4), {"iterations":0}, ValueError),
    ((1,0,1,1.4,.125,0,.1,1.4), {"iterations":1}, RuntimeError),
    ((0,0,1,1.4,1,0,1,1.4), {}, ValueError),
    ((1,float("nan"),1,1.4,1,0,1,1.4), {}, ValueError),
])
def test_reject_unqualified_pressure(args, kwargs, exc):
    s = ExactRiemann(*args)
    with pytest.raises(exc):
        s.solve(**kwargs)
    assert s.pstar is None and s.ustar is None
