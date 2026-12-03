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
