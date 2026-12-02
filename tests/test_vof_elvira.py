"""PLIC planar exactness against independent polygon clipping."""
import math

import pytest
import torch

from tensorfvm.vof_plic import advect_plic, reconstruct


def clipped_plane(nx, ny, c):
    field = torch.empty((9, 9), dtype=torch.float64)
    for j in range(9):
        for i in range(9):
            corners = [(i,j), (i+1,j), (i+1,j+1), (i,j+1)]
            polygon = []
            for (x, y), (xx, yy) in zip(corners, corners[1:] + corners[:1]):
                left = nx*x + ny*y - c
                right = nx*xx + ny*yy - c
                if (left < 0) != (right < 0):
                    f = left / (left-right)
                    polygon.append((x-i + f*(xx-x), y-j + f*(yy-y)))
                if right < 0:
                    polygon.append((xx-i, yy-j))
            cross = sum(x*yy - xx*y for (x, y), (xx, yy)
                        in zip(polygon, polygon[1:] + polygon[:1]))
            field[j, i] = 0.5 * abs(cross)
    return field


@pytest.mark.parametrize("angle", [3, 17, 33, 41, 45, 56, 84, 112, 148, 181, 213, 247, 308, 358])
def test_elvira_recovers_oblique_normal(angle):
    nx, ny = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for shift in (-0.15, 0.11, 0.30):
        field = clipped_plane(nx, ny, 4.5*(nx + ny) + shift)
        normals, _ = reconstruct(field, method="elvira")
        x, y = normals[4, 4].tolist()
        angle_error = abs(math.atan2(x*ny - y*nx, x*nx + y*ny))
        assert angle_error < 2e-14


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_elvira_transports_a_plane_at_noninteger_courant_numbers(order):
    nx, ny = 0.6, -0.8
    c = 4.5*(nx + ny) + 0.17
    initial = clipped_plane(nx, ny, c)
    u = torch.full((9, 10), 0.31, dtype=initial.dtype)
    v = torch.full((10, 9), -0.27, dtype=initial.dtype)
    moved = advect_plic(initial, u, v, 1., 1., 1., order=order, reconstruction="elvira")
    exact = clipped_plane(nx, ny, c + nx*0.31 - ny*0.27)
    torch.testing.assert_close(moved[3:-3, 3:-3], exact[3:-3, 3:-3], rtol=0., atol=3e-14)


def test_mirrored_equal_residual_slopes_preserve_reflection():
    from tensorfvm.vof_plic import reconstruct

    # At this unresolved tip the best left and right ELVIRA slopes are
    # opposite. Roundoff in an adjoining almost-full cell cannot resolve them.
    alpha = torch.ones((7, 7), dtype=torch.float64)
    alpha[3, 3], alpha[4, 3] = .99896580290765, .97399557834785
    alpha[3, 2] -= 1.5e-15
    for field in (alpha, alpha.flip(1)):
        normal, _ = reconstruct(field, method="elvira")
        torch.testing.assert_close(normal[3, 3], alpha.new_tensor([0., 1.]), rtol=0., atol=1.e-12)
