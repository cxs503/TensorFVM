import numpy as np
import pytest
import torch

from scripts.verify_hysing_cut_link_projection import circle_links, plic_links, projection


def test_horizontal_fraction_intersects_link_using_both_half_cells():
    field = torch.zeros((8, 11),dtype=torch.float64)
    field[:3] = 1.
    field[3] = .8
    x,y = plic_links(field)
    np.testing.assert_allclose(y[:,5],[1.,1.,1.,.3,0.,0.,0.],atol=1e-14)
    np.testing.assert_allclose(x[:,5],[1.,1.,1.,1.,0.,0.,0.,0.],atol=1e-14)
    u,v = projection((x,y),1000.,1.,.04,.98)
    assert max(abs(u).max(),abs(v).max()) < 1e-10


def test_circular_link_lengths_sum_to_exact_chord():
    n=13
    dx=.5/n
    x,y=circle_links(n)
    height=(np.arange(4*n)+.5)*dx-.5
    width=(np.arange(2*n)+.5)*dx-.5
    for axis,length,offset in [(1,x,height),(0,y,width)]:
        chord=2*np.sqrt(np.maximum(0,.25**2-offset**2))
        np.testing.assert_allclose(dx*(1-length).sum(axis=axis),chord,atol=3e-15)


@pytest.mark.parametrize("width", [1.e-12, 2.**-56, float.fromhex("0x1p-1074")])
@pytest.mark.parametrize("transpose", [False, True])
def test_centered_parallel_pressure_strip_is_half_liquid(width, transpose):
    from tensorfvm.vof_plic import pressure_link_liquid_fractions

    alpha = torch.zeros((9, 11), dtype=torch.float64)
    alpha[:4] = 1.
    alpha[4] = .5
    for field in (alpha, 1.-alpha):
        x, y = pressure_link_liquid_fractions(field.T if transpose else field, width=width)
        assert (y[4,4] if transpose else x[4,4]).item() == .5


@pytest.mark.parametrize("width",[.5,1.])
def test_disk_strip_sums_equal_circle_band_integrals(width):
    from scripts.verify_hysing_disk_pressure_strips import disk_strips

    n = 13
    h = .5/n
    for axis,liquid in enumerate(disk_strips(n,width)):
        gas_by_band = (1.-liquid).sum(axis=1-axis)*width*h*h
        centres = (np.arange(len(gas_by_band))+.5)*h-.5
        def integral(x):
            # Primitive of the full circular chord 2 sqrt(R²-x²).
            r = .25
            z = np.clip(x,-r,r)
            return z*np.sqrt(np.maximum(r*r-z*z,0.))+r*r*np.arcsin(z/r)
        exact = integral(centres+.5*width*h)-integral(centres-.5*width*h)
        np.testing.assert_allclose(gas_by_band,exact,atol=1.e-15,rtol=0.)
