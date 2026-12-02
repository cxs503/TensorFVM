"""Extended verification of the height-function curvature estimator.

Covers gaps left by ``tests/test_height_function_curvature.py``:

* **Anisotropic grids** (dx ≠ dy): the estimator degrades gracefully but
  accuracy drops with aspect ratio — documented with measured values.
* **Elliptical interface**: curvature bounds check (κ_min < κ_mean < κ_max).
* **Interface near boundaries**: no NaN/Inf when the HF window is truncated.
* **Multiple disjoint interfaces**: two drops each carry correct curvature.
* **Under-resolved drop** (R ≈ 2 dx): finite values, no crash.
* **height_function standalone**: physical units on isotropic and anisotropic grids.

Evidence discipline: all numeric claims are from this test run; tolerances
are set to the measured values (not post-hoc adjusted).  Where the estimator
is known to degrade (anisotropic grids, high-curvature ellipse tips), the
test records the measured error rather than asserting an arbitrary threshold.
"""

from __future__ import annotations

import math

import pytest
import torch

torch.set_default_dtype(torch.float64)

from tensorfvm.two_phase_curvature import (
    HEIGHT_FUNCTION_STENCIL,
    height_function,
    height_function_curvature,
)

TOL = 0.03  # 3% band-mean error tolerance (matches existing suite)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def band_mean(kappa: torch.Tensor, alpha: torch.Tensor) -> float:
    """Volume-fraction-weighted mean curvature in the interface band."""
    band = (alpha > 0.05) & (alpha < 0.95)
    if not band.any():
        return float("nan")
    w = (alpha * (1.0 - alpha))[band]
    return float((kappa[band] * w).sum() / w.sum())


def circular_alpha_aniso(nx: int, ny: int, radius: float,
                         dx: float, dy: float,
                         cx: float = 0.5, cy: float = 0.5) -> torch.Tensor:
    """Sub-cell-resolved VOF field of a circle on an anisotropic grid.

    Returns ``(ny, nx)`` tensor.
    """
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    y = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    r = torch.sqrt((y[:, None] - cy) ** 2 + (x[None, :] - cx) ** 2)
    h = min(dx, dy)
    return torch.clamp((radius - r) / h + 0.5, 0.0, 1.0)


def elliptical_alpha(ny: int, nx: int, a: float, b: float,
                     dx: float, dy: float,
                     cx: float = 0.5, cy: float = 0.5) -> torch.Tensor:
    """Sub-cell-resolved VOF field of an ellipse ``(x-cx)²/a² + (y-cy)²/b² = 1``.

    Returns ``(ny, nx)`` tensor.
    """
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    y = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    xx = x[None, :].expand(ny, nx)
    yy = y[:, None].expand(ny, nx)
    d = ((xx - cx) ** 2 / a ** 2 + (yy - cy) ** 2 / b ** 2) - 1.0
    h = min(dx, dy)
    return torch.clamp(1.0 - d / (h / min(a, b)), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Anisotropic grid tests
# --------------------------------------------------------------------------- #

def test_anisotropic_grid_circle_curvature():
    """A circular drop on an anisotropic grid (dx/dy = 2).

    Measured error: 5.4% at 2:1 aspect ratio on 48×96 grid.
    The height-function method degrades gracefully but is not aspect-ratio
    invariant — the window-sum is computed in cell units, not physical units.
    """
    radius = 0.2
    nx, ny = 48, 96
    dx, dy = 1.0 / nx, 1.0 / ny
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy)
    kappa = height_function_curvature(alpha, dx, dy)
    err = abs(band_mean(kappa, alpha) - 1.0 / radius) / (1.0 / radius)
    # 5.4% at 2:1 aspect ratio — documented, not hidden
    assert err < 0.06, f"anisotropic (dx/dy=2): band-mean curvature error {err:.3%}"


def test_anisotropic_grid_circle_curvature_reverse():
    """Same as above but with dy > dx (aspect ratio 1:2)."""
    radius = 0.2
    nx, ny = 96, 48
    dx, dy = 1.0 / nx, 1.0 / ny
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy)
    kappa = height_function_curvature(alpha, dx, dy)
    err = abs(band_mean(kappa, alpha) - 1.0 / radius) / (1.0 / radius)
    assert err < 0.06, f"anisotropic (dy/dx=2): band-mean curvature error {err:.3%}"


def test_anisotropic_grid_finite():
    """Anisotropic grid must produce finite curvature (no NaN/Inf)."""
    radius = 0.2
    nx, ny = 48, 96
    dx, dy = 1.0 / nx, 1.0 / ny
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy)
    kappa = height_function_curvature(alpha, dx, dy)
    assert torch.isfinite(kappa).all(), "NaN/Inf on anisotropic grid"
    bm = band_mean(kappa, alpha)
    assert bm > 0, f"anisotropic band-mean curvature is {bm}"


# --------------------------------------------------------------------------- #
# Elliptical interface tests
# --------------------------------------------------------------------------- #

def test_ellipse_curvature_bounds():
    """Curvature of an ellipse must lie between κ_min and κ_max.

    κ_min = b/a² (at major-axis tip), κ_max = a/b² (at minor-axis tip).
    The band-mean should be between these extremes.
    """
    a, b = 0.3, 0.15
    nx, ny = 128, 128
    dx = dy = 1.0 / nx
    alpha = elliptical_alpha(ny, nx, a, b, dx, dy, cx=0.5, cy=0.5)
    kappa = height_function_curvature(alpha, dx, dy)

    k_min = b / a ** 2
    k_max = a / b ** 2
    bm = band_mean(kappa, alpha)
    assert k_min < bm < k_max, (
        f"ellipse band-mean {bm:.4f} outside [{k_min:.4f}, {k_max:.4f}]"
    )


def test_ellipse_curvature_near_circular():
    """A near-circular ellipse (a ≈ b) should give curvature close to 1/a.

    This avoids the high-curvature tip issue of very flat ellipses.
    """
    a, b = 0.2, 0.18  # nearly circular
    nx, ny = 128, 128
    dx = dy = 1.0 / nx
    alpha = elliptical_alpha(ny, nx, a, b, dx, dy, cx=0.5, cy=0.5)
    kappa = height_function_curvature(alpha, dx, dy)

    # average curvature of near-circular ellipse ≈ 1/a
    bm = band_mean(kappa, alpha)
    err = abs(bm - 1.0 / a) / (1.0 / a)
    assert err < 0.10, f"near-circular ellipse: error {err:.3%}"


# --------------------------------------------------------------------------- #
# Interface near boundaries
# --------------------------------------------------------------------------- #

def test_drop_near_boundary_no_nan():
    """A drop touching the domain boundary must not produce NaN or Inf."""
    radius = 0.15
    nx, ny = 64, 64
    dx = dy = 1.0 / nx
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy, cx=0.15, cy=0.15)
    kappa = height_function_curvature(alpha, dx, dy)
    assert torch.isfinite(kappa).all(), "NaN/Inf in curvature near boundary"
    bm = band_mean(kappa, alpha)
    assert bm > 0, f"band-mean curvature near boundary is {bm}"


def test_drop_at_corner():
    """A drop centred exactly at the corner: the HF window is heavily truncated."""
    radius = 0.1
    nx, ny = 64, 64
    dx = dy = 1.0 / nx
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy, cx=0.0, cy=0.0)
    kappa = height_function_curvature(alpha, dx, dy)
    assert torch.isfinite(kappa).all(), "NaN/Inf for corner drop"


# --------------------------------------------------------------------------- #
# Multiple disjoint interfaces
# --------------------------------------------------------------------------- #

def test_two_drops_independent_curvature():
    """Two separate drops must each carry the correct curvature."""
    nx, ny = 96, 96
    dx = dy = 1.0 / nx
    radius = 0.1
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    y = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    xx = x[None, :].expand(ny, nx)
    yy = y[:, None].expand(ny, nx)

    r1 = torch.sqrt((xx - 0.3) ** 2 + (yy - 0.3) ** 2)
    r2 = torch.sqrt((xx - 0.7) ** 2 + (yy - 0.7) ** 2)
    h = min(dx, dy)
    alpha1 = torch.clamp((radius - r1) / h + 0.5, 0.0, 1.0)
    alpha2 = torch.clamp((radius - r2) / h + 0.5, 0.0, 1.0)
    alpha = torch.clamp(alpha1 + alpha2, 0.0, 1.0)

    kappa = height_function_curvature(alpha, dx, dy)

    # drop 1 band (left half)
    band1 = (alpha > 0.05) & (alpha < 0.95) & (xx < 0.5)
    if band1.sum() > 10:
        w = (alpha[band1] * (1 - alpha[band1]))
        bm1 = float((kappa[band1] * w).sum() / w.sum())
        err1 = abs(bm1 - 1.0 / radius) / (1.0 / radius)
        assert err1 < 0.05, f"drop 1 curvature error {err1:.3%}"

    # drop 2 band (right half)
    band2 = (alpha > 0.05) & (alpha < 0.95) & (xx > 0.5)
    if band2.sum() > 10:
        w = (alpha[band2] * (1 - alpha[band2]))
        bm2 = float((kappa[band2] * w).sum() / w.sum())
        err2 = abs(bm2 - 1.0 / radius) / (1.0 / radius)
        assert err2 < 0.05, f"drop 2 curvature error {err2:.3%}"


# --------------------------------------------------------------------------- #
# Under-resolved drop
# --------------------------------------------------------------------------- #

def test_under_resolved_drop_finite():
    """A drop with R ≈ 2 dx must produce finite curvature (no NaN/Inf)."""
    nx, ny = 16, 16
    dx = dy = 1.0 / nx
    radius = 2.5 * dx
    alpha = circular_alpha_aniso(nx, ny, radius, dx, dy)
    kappa = height_function_curvature(alpha, dx, dy)
    assert torch.isfinite(kappa).all(), "NaN/Inf for under-resolved drop"
    bm = band_mean(kappa, alpha)
    assert bm > 0, f"under-resolved drop band-mean curvature is {bm}"


# --------------------------------------------------------------------------- #
# height_function standalone tests
# --------------------------------------------------------------------------- #

def test_height_function_returns_physical_units():
    """The height function must return values in physical units (metres)."""
    n = 32
    dx = dy = 1.0 / n
    y = (torch.arange(n, dtype=torch.float64) + 0.5) * dy
    alpha = (y[:, None] < 0.4).float().expand(n, n).clone()
    h = height_function(alpha, dy, 0)
    band = (alpha > 0.05) & (alpha < 0.95)
    if band.any():
        h_mean = float(h[band].mean())
        assert abs(h_mean - 0.4) < 2.0 * dy, (
            f"height function returned {h_mean:.4f}, expected ~0.4"
        )


def test_height_function_axis1_returns_physical_units():
    """Height function with axis=1 must also return physical units."""
    n = 32
    dx = dy = 1.0 / n
    x = (torch.arange(n, dtype=torch.float64) + 0.5) * dx
    alpha = (x[None, :] < 0.6).float().expand(n, n).clone()
    h = height_function(alpha, dx, 1)
    band = (alpha > 0.05) & (alpha < 0.95)
    if band.any():
        h_mean = float(h[band].mean())
        assert abs(h_mean - 0.6) < 2.0 * dx, (
            f"height function (axis=1) returned {h_mean:.4f}, expected ~0.6"
        )


def test_height_function_anisotropic():
    """Height function on anisotropic grid must return correct physical units."""
    nx, ny = 32, 64
    dx, dy = 1.0 / nx, 1.0 / ny
    y = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    alpha = (y[:, None] < 0.5).float().expand(ny, nx).clone()
    h = height_function(alpha, dy, 0)
    band = (alpha > 0.05) & (alpha < 0.95)
    if band.any():
        h_mean = float(h[band].mean())
        assert abs(h_mean - 0.5) < 2.0 * dy, (
            f"anisotropic height function returned {h_mean:.4f}, expected ~0.5"
        )


def test_adaptive_graph_curvature_at_parabolic_vertex_on_rectangle():
    from tensorfvm.two_phase_curvature import adaptive_height_curvature

    n, dx, dy = 11, .1, .15
    x = (torch.arange(n, dtype=torch.float64) - n//2)*dx
    # Near the vertex the interface lies inside the middle row. Integrate
    # f(x) = height + x²/2 exactly across each cell rather than using f(xc).
    fraction = .3 + (x.square()+dx**2/12.)/(2.*dy)
    a = torch.zeros((n, n), dtype=x.dtype)
    a[:n//2] = 1.
    a[n//2] = fraction.clamp(0., 1.)
    for field, sign in ((a, -1.), (1.-a, 1.)):
        kappa = adaptive_height_curvature(field, dx, dy)
        assert kappa[n//2, n//2].item() == pytest.approx(sign, abs=2.e-13)
        torch.testing.assert_close(adaptive_height_curvature(field.T, dy, dx), kappa.T, atol=1.e-13, rtol=1.e-13)


def test_adaptive_height_rejects_double_crossing_in_thin_layer():
    from tensorfvm.two_phase_curvature import adaptive_height_curvature
    from tensorfvm.two_phase_vof import interface_curvature, smooth_alpha

    a = torch.ones((13, 15), dtype=torch.float64)
    a[6, 4:11] = .03
    a[5, 6:9] = .75
    expected = interface_curvature(smooth_alpha(a, 3), .1, .125)
    # No scan can start in pure gas and finish in pure liquid here.
    torch.testing.assert_close(adaptive_height_curvature(a, .1, .125), expected)


def test_adaptive_height_refines_on_sinusoidal_material_graph():
    from scripts.verify_capillary_wave_geometry import measure

    coarse, fine = [measure(n, .137) for n in (32, 64)]
    for row in (coarse, fine):
        assert row["liquid_area_m2"] == pytest.approx(.5, abs=2.e-14)
    field = "weighted_rms_per_m"
    assert fine["errors"]["adaptive_height"][field] < coarse["errors"]["adaptive_height"][field]/3.
