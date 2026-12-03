import numpy as np
import pytest
import torch

from scripts.verify_hysing_gas_covariance import polygon_distribution
from scripts.verify_plic_parallel_band import clip
from tensorfvm.verification.bubble_rise import plic_phase_covariance, second_moment_aspect
from tensorfvm.vof_plic import cut_centered_moments


def test_subcell_covariance_retains_intrinsic_width_of_full_and_partial_strips():
    f = torch.zeros((5, 7), dtype=torch.float64)
    f[2, 1:6] = 1.
    dx, dy = .2, .35
    expected = torch.diag(f.new_tensor([(5*dx)**2, dy**2]))/12.
    torch.testing.assert_close(plic_phase_covariance(f, dx, dy), expected)
    assert second_moment_aspect(f, dx, dy, reconstruction="youngs") == pytest.approx(5*dx/dy)
    # A vertical slab with full-height partial columns at both sides.
    f[:] = 0.
    f[:, 2:5] = 1.
    f[:, 1], f[:, 5] = .25, .75
    expected = torch.diag(f.new_tensor([(4*dx)**2, (5*dy)**2]))/12.
    torch.testing.assert_close(plic_phase_covariance(f, dx, dy), expected)
    assert torch.isnan(plic_phase_covariance(0.*f, dx, dy)).all()


def test_triangle_quadrature_for_all_three_cut_moments():
    # Three degree-two exact quadrature points per fan triangle.
    rule = (np.eye(3)*.5 + 1/6)
    square = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    rng = np.random.default_rng(935)
    for angle in [0., np.pi/2, *rng.uniform(-np.pi,np.pi,55)]:
        n = np.array([np.cos(angle), np.sin(angle)])
        p = np.asarray(clip(square,n,.5*n.sum()+rng.uniform(-.47,.47))) - .5
        ref = np.zeros(3)
        area = 0.
        for a,b in zip(p[1:-1],p[2:]):
            d,e = a-p[0],b-p[0]
            w = abs(d[0]*e[1]-d[1]*e[0])/2
            x,y = (rule@np.array([p[0],a,b])).T
            ref += w*np.array([x@x,x@y,y@y])/3.
            area += w
        _, result = cut_centered_moments(torch.tensor(area,dtype=torch.float64),torch.from_numpy(n),include_second=True)
        np.testing.assert_allclose(result.numpy(),ref,atol=3e-15,rtol=0.)


def test_polygon_covariance_of_translated_rotated_rectangle():
    angle = .71
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    vertices = np.array([[-2.,-.5],[2.,-.5],[2.,.5],[-2.,.5]])@rot.T + [5., -10.]
    exact = rot@np.diag([16.,1.])@rot.T/12.
    for ring in (vertices,vertices[::-1]):
        cov, between = polygon_distribution([ring])
        np.testing.assert_allclose(cov,exact,atol=1e-14,rtol=0.)
        np.testing.assert_allclose(between,0.,atol=1e-15)
    delta = np.array([4., -5.])
    cov, between = polygon_distribution([vertices, vertices+delta])
    np.testing.assert_allclose(cov, exact+np.outer(delta,delta)/4., atol=2e-14)
    np.testing.assert_allclose(between, np.outer(delta,delta)/4., atol=2e-14)
