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
@pytest.mark.parametrize("method", ["elvira", "lvira", "lvira_l1"])
def test_volume_fit_recovers_oblique_normal(angle, method):
    nx, ny = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for shift in (-0.15, 0.11, 0.30):
        field = clipped_plane(nx, ny, 4.5*(nx + ny) + shift)
        normals, _ = reconstruct(field, method=method)
        x, y = normals[4, 4].tolist()
        angle_error = abs(math.atan2(x*ny - y*nx, x*nx + y*ny))
        assert angle_error < 2e-14


@pytest.mark.parametrize("order", ["xy", "yx"])
@pytest.mark.parametrize("method", ["elvira", "lvira", "lvira_l1"])
def test_volume_fit_transports_a_plane_at_noninteger_courant_numbers(order, method):
    nx, ny = 0.6, -0.8
    c = 4.5*(nx + ny) + 0.17
    initial = clipped_plane(nx, ny, c)
    u = torch.full((9, 10), 0.31, dtype=initial.dtype)
    v = torch.full((10, 9), -0.27, dtype=initial.dtype)
    moved = advect_plic(initial, u, v, 1., 1., 1., order=order, reconstruction=method)
    exact = clipped_plane(nx, ny, c + nx*0.31 - ny*0.27)
    torch.testing.assert_close(moved[3:-3, 3:-3], exact[3:-3, 3:-3], rtol=0., atol=3e-14)


@pytest.mark.parametrize("method", ["elvira", "lvira", "lvira_l1"])
def test_mirrored_equal_residual_slopes_preserve_reflection(method):
    from tensorfvm.vof_plic import reconstruct

    # At this unresolved tip the best left and right ELVIRA slopes are
    # opposite. Roundoff in an adjoining almost-full cell cannot resolve them.
    alpha = torch.ones((7, 7), dtype=torch.float64)
    alpha[3, 3], alpha[4, 3] = .99896580290765, .97399557834785
    alpha[3, 2] -= 1.5e-15
    for field in (alpha, alpha.flip(1)):
        normal, _ = reconstruct(field, method=method)
        torch.testing.assert_close(normal[3, 3], alpha.new_tensor([0., 1.]), rtol=0., atol=1.e-12)


def test_iterative_fit_reduces_volume_residual_for_an_independent_disk():
    from scripts.verify_plic_disk_geometry import measure

    runs = [measure(32, .25, (.487,.513), method) for method in ("elvira", "lvira")]
    assert runs[1]["stencil_rms_fraction"] < runs[0]["stencil_rms_fraction"]
    assert runs[1]["symmetric_difference_over_disk"] < .002


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("reflect", [False, True])
def test_height_moments_integrate_a_contained_parabola(transpose, reflect):
    import numpy as np
    from tensorfvm.vof_plic import parabolic_height_moments

    # Independent vertical strip integrals. Three-point Gauss is exact
    # through degree five, including the squared quadratic in the y moment.
    x, w = np.polynomial.legendre.leggauss(3)
    x, w = x/2, w/2
    field = torch.zeros((7, 5), dtype=torch.float64)
    field[:3] = 1.
    for i in range(1, 4):
        t = x + i - 2
        height = .42 + .11*t + .09*t*t
        field[3, i] = float(w @ height)
    height = .42 + .11*x + .09*x*x
    expected = field.new_tensor([w @ (x*height), w @ ((height**2-height)/2)])
    if reflect:
        field = field.flip(0)
        expected[1] *= -1
    if transpose:
        field = field.T
        expected = expected.flip(0)
    moment, valid = parabolic_height_moments(field)
    idx = (2, 3) if transpose else (3, 2)
    assert valid[idx]
    torch.testing.assert_close(moment[idx], expected, rtol=0., atol=3.e-16)


def test_height_moment_fit_rejects_an_isolated_subcell_drop():
    from tensorfvm.vof_plic import parabolic_height_moments

    field = torch.zeros((7, 7), dtype=torch.float64)
    field[3, 3] = .4
    moment, valid = parabolic_height_moments(field)
    assert not valid.any()
    assert not moment.any()


@pytest.mark.parametrize("constant,slope,quadratic", [
    (.08, .53, .12), (.92, -.56, -.16), (.99, .0, .22), (.1, .7, 0.)])
@pytest.mark.parametrize("reverse", [False, True])
def test_clipped_height_matches_independent_strip_integrals(constant, slope, quadratic, reverse):
    from scipy.integrate import quad
    from tensorfvm.vof_plic import parabolic_height_moments

    def height(x, j):
        return min(1., max(0., 3 + constant + slope*x + quadratic*x*x - j))

    field = torch.zeros((7, 5), dtype=torch.float64)
    for i in range(5):
        for j in range(7):
            field[j, i] = quad(lambda x: height(x, j), i-2.5, i-1.5,
                               epsabs=1.e-14, epsrel=1.e-13)[0]
    expected = field.new_tensor([
        quad(lambda x: x*height(x, 3), -.5, .5, epsabs=1.e-14)[0],
        quad(lambda x: (height(x, 3)**2-height(x, 3))/2, -.5, .5, epsabs=1.e-14)[0],
    ])
    if reverse:
        field = field.flip(0).T
        expected = expected.flip(0) * field.new_tensor([-1., 1.])
    idx = (2, 3) if reverse else (3, 2)
    fitted, valid = parabolic_height_moments(field, clip_faces=True)
    assert valid[idx]
    torch.testing.assert_close(fitted[idx], expected, rtol=0., atol=2.e-11)


def test_clipped_height_reconciles_inconsistent_neighbour_and_cell_volumes():
    from scipy.integrate import quad
    from tensorfvm.vof_plic import _fit_clipped_height

    def height(x):
        return min(1., max(0., .11 + .74*x - .28*(x*x - 1/12)))

    exact = [quad(fn, -.5, .5, epsabs=1.e-13, epsrel=1.e-13)[0] for fn in
             (height, lambda x: x*height(x), lambda x: (height(x)**2-height(x))/2)]
    inputs = [torch.tensor([v], dtype=torch.float64) for v in (exact[0], .9, .74, -.28)]
    moment, valid = _fit_clipped_height(*inputs)
    assert valid.item()
    torch.testing.assert_close(moment[0], moment.new_tensor(exact[1:]), rtol=0., atol=2.e-13)


def test_absolute_angle_step_finds_weighted_median_and_tie_midpoint():
    from tensorfvm.vof_plic import _absolute_fit_step

    roots = torch.tensor([[-.2, .1, .3], [-.2, .1, .3], [-.2, .1, .3]], dtype=torch.float64)
    slopes = torch.tensor([[1., -5., 3.], [1., 0., -1.], [0., 0., 0.]], dtype=roots.dtype)
    step = _absolute_fit_step((-slopes*roots)[:, None], slopes[:, None])
    torch.testing.assert_close(step, roots.new_tensor([.1, .05, 0.]), rtol=0., atol=1e-14)


def test_reflected_thin_column_does_not_pick_a_transverse_sign():
    patch = torch.ones((3,3),dtype=torch.float64)
    patch[:,1] = patch.new_tensor([.995, .878, .943])
    for field, expected in ((patch,[0.,1.]), (1-patch,[0.,-1.]), (patch.T,[1.,0.])):
        normal, _ = reconstruct(field,method="lvira_l1")
        torch.testing.assert_close(normal[1,1],patch.new_tensor(expected),atol=1e-12,rtol=0.)


def test_nearly_balanced_absolute_weights_keep_the_median_interval():
    from tensorfvm.vof_plic import _absolute_fit_step
    slopes=torch.tensor([[[1.,1.+2e-11]]],dtype=torch.float64)
    roots=slopes.new_tensor([[[-.1,.3]]])
    torch.testing.assert_close(_absolute_fit_step(-slopes*roots,slopes),
                               slopes.new_tensor([.1]),atol=1e-12,rtol=0.)
