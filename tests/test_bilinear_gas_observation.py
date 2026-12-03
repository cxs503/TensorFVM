import math

import pytest
import torch
from scipy.integrate import quad

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_verification.geometry import circle_cell_moments


def test_quarter_disk_bilinear_velocity_and_mixed_moment():
    # Single unit cell covering the upper-right quarter disk. The exact integral
    # of xy is R^4/8 and its gas mean is R²/(2π).
    f, m, xy = circle_cell_moments(1, 1, centre=(0., 0.), radius=1., include_xy=True)
    assert xy.item() == pytest.approx(1/8 - 1/3 + math.pi/16, abs=1e-14)
    endpoints = torch.tensor([[[0., 0.]], [[0., 1.]]], dtype=f.dtype)
    args = dict(vertical_face_velocity=endpoints, compute_circularity=False, centered_gas_moments=m)
    result = bubble_metrics(1-f, 1., 1., centered_gas_xy_moment=xy, **args)
    assert result["rise_velocity"] == pytest.approx(1/(2*math.pi), abs=1e-14)
    affine = bubble_metrics(1-f, 1., 1., **args)["rise_velocity"]
    assert abs(affine - result["rise_velocity"]) > .01
    with pytest.raises(ValueError, match="face endpoints"):
        bubble_metrics(1-f, 1., 1., vertical_face_velocity=endpoints[..., 0],
                       centered_gas_moments=m, centered_gas_xy_moment=xy)


def test_offcentre_disk_mixed_moments_on_rectangular_cells():
    nx, ny, dx, dy = 12, 9, .07, .13
    cx, cy, r = .412, .568, .263
    f, _, xy = circle_cell_moments(nx, ny, nx*dx, ny*dy, (cx, cy), r, include_xy=True)
    for j, i in torch.nonzero((f > 0) & (f < 1)).tolist():
        xc, yc = (i+.5)*dx, (j+.5)*dy
        left, right = max(i*dx, cx-r), min((i+1)*dx, cx+r)
        def integrand(x):
            chord = math.sqrt(max(0., r*r-(x-cx)**2))
            low, high = max(j*dy, cy-chord), min((j+1)*dy, cy+chord)
            if low >= high:
                return 0.
            return (x-xc)*(high-low)*(.5*(high+low)-yc)
        breaks = []
        for edge in (j*dy, (j+1)*dy):
            if abs(edge-cy) < r:
                q = math.sqrt(r*r-(edge-cy)**2)
                breaks.extend(x for x in (cx-q, cx+q) if left < x < right)
        ref = quad(integrand, left, right, points=breaks, epsabs=1e-18)[0]/(dx*dy)**2
        assert xy[j, i].item() == pytest.approx(ref, abs=2e-13)
