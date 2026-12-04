import pytest
import torch

from tensorfvm.vof_plic import phase_strip_moment_bounds


def test_extreme_moments_force_packed_interval():
    g=torch.tensor([.2,.8],dtype=torch.float64)
    cap=g*(1-g)/2
    for moment, expected in [(cap,torch.minimum(g,g.new_tensor(.4))),
                             (-cap,(g-.6).clamp_min(0.))]:
        low,high=phase_strip_moment_bounds(g,moment,.4)
        torch.testing.assert_close(low,expected,atol=1e-14,rtol=0.)
        torch.testing.assert_close(high,expected,atol=1e-14,rtol=0.)


@pytest.mark.parametrize("g", [0., .001, .25, 1.])
def test_complementary_strips(g):
    for width in (0., .125, .5, 1.):
        low,high=phase_strip_moment_bounds(g,0.,width)
        lrev,hrev=phase_strip_moment_bounds(g,0.,1.-width)
        assert low+hrev==pytest.approx(g,abs=1e-14)
        assert high+lrev==pytest.approx(g,abs=1e-14)


def test_impossible_moment_is_rejected():
    with pytest.raises(ValueError):
        phase_strip_moment_bounds(.1,.06,.25)
