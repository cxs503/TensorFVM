import math

import pytest
import torch
from scipy.integrate import quad

from tensorfvm.vof_verification import circle_alpha, ellipse_alpha
from scripts.verify_capillary_drop_oscillation import directional_quadrupole


def test_rotated_disk_matches_disk_intersections_and_small_interior_ellipse():
    args = (14, 19, 1.4, 1.7, (.53, .31))
    for angle in (0., .64):
        torch.testing.assert_close(ellipse_alpha(*args, (.37,.37), angle), circle_alpha(*args,.37),
                                   atol=6e-14,rtol=0.)
    one = ellipse_alpha(1, 1, 2., 3., (.7, 1.2), (.04,.012), .91)
    assert one.item()*6. == pytest.approx(math.pi*.04*.012, abs=2e-16)


def test_rotated_ellipse_cut_cells_and_mode_direction():
    a,b,angle = .33,.15,.52
    dx,dy,cx,cy = .063,.041,.53,.44
    f = ellipse_alpha(18,23,18*dx,23*dy,(cx,cy),(a,b),angle)
    c,s = math.cos(angle),math.sin(angle)
    rx, ry = math.hypot(a*c,b*s), math.hypot(a*s,b*c)
    cov = c*s*(a*a-b*b)
    for j,i in torch.nonzero((f>0)&(f<1)).tolist():
        lo,hi = max(i*dx-cx,-rx),min((i+1)*dx-cx,rx)
        yl,yh = j*dy-cy,(j+1)*dy-cy
        def height(x):
            mid = cov*x/rx**2
            half = a*b/rx*math.sqrt(max(0.,1.-(x/rx)**2))
            return max(0.,min(yh,mid+half)-max(yl,mid-half))
        pts = []
        for y in (yl,yh):
            if abs(y)<ry:
                h = a*b/ry*math.sqrt(1.-(y/ry)**2)
                pts.extend(x for x in (cov*y/ry**2-h,cov*y/ry**2+h) if lo<x<hi)
        area = quad(height,lo,hi,points=pts,epsabs=1e-15)[0]
        assert f[j,i].item() == pytest.approx(area/(dx*dy),abs=6e-13)
    assert f.sum().item()*dx*dy == pytest.approx(math.pi*a*b,abs=2e-15)
    aligned, cross = directional_quadrupole(f,dx,dy,angle)
    assert aligned == pytest.approx((a*a-b*b)/(a*a+b*b),abs=.005)
    assert abs(cross)<.005
