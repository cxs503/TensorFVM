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
