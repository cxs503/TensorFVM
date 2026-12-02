"""Height-function interface curvature for VOF fields (2-D).

Why this module exists
----------------------
``tensorfvm.two_phase_vof.interface_curvature`` differentiates the *cell
centred* normals with central differences: ``kappa = div(n)``, ``n = -grad(alpha)/|grad(alpha)|``.
That estimator is the historical default and is exact for a linear profile, but
it is not a convergent curvature estimator for a VOF colour function: the
magnitude is a grid-noise amplifier, and the band-averaged error of a static
circle does not fall with refinement.  Measured on the platform's own
verification case (R = 0.2 m, sigma/R = 0.35 Pa, ``docs/two-phase-surface-tension-audit``)
the band-mean error is

    n =  24   32   48   64
        +0.3% +10.0% +30.6% +2.4%

i.e. non-monotone and > 30% at n = 48.  That is a *verification* gap, not a
solver instability (the Young-Laplace pressure jump is inside 3% on all four
grids), but it blocks the claim "discrete curvature converges".

The fix implemented here is the height-function (HF) method, the standard VOF
curvature technique of Cummins, Francois & Kothe (2005), Francois et al. (2006)
and Popinet (2009):

* for each interface cell pick the scan direction in which the interface is
  most nearly perpendicular to the scan lines (``|n_y| >= |n_x|`` -> vertical
  scan); the height function is then single-valued,
* sample the interface height on three adjacent scan lines as the column sum
  of the volume fraction over a ``2m+1`` window,
* differentiate the height function twice with the central stencil and use the
  graph formula ``kappa = ± h'' / (1 + h'^2)^{3/2}``.

A smoothed normal selects the graph axis. All neighbouring column sums in
one derivative stencil use a common orientation. Reversing the phase side
reverses both the signed graph height and the normal factor in the curvature,
so the formula can be evaluated directly from the liquid-column sums.

Conventions match :func:`tensorfvm.two_phase_vof.interface_curvature`: the
normal points from liquid (``alpha ~ 1``) to gas (``alpha ~ 0``) and
``kappa = div(n)``, so for a circular drop of radius ``R`` the sign is
``kappa = +1/R`` everywhere on the interface.

References
----------
* Cummins, Francois & Kothe, Comput. Struct. 83 (2005) 425-434.
* Francois et al., J. Comput. Phys. 213 (2006) 141-173 (balanced CSF forces).
* Popinet, J. Comput. Phys. 228 (2009) 5838-5867 (height-function curvature).

All tensors are ``float64``, consistent with :mod:`tensorfvm.two_phase_vof`.
"""

from __future__ import annotations

import torch

from .two_phase_vof import interface_curvature, smooth_alpha

__all__ = [
    "HEIGHT_FUNCTION_STENCIL",
    "height_function",
    "height_function_curvature",
    "adaptive_height_curvature",
]

#: half width (in cells) of the column-sum window used to sample the interface
#: height.  ``2*3+1 = 7`` cells is the value recommended by Popinet (2009) for
#: a second-order height function.
HEIGHT_FUNCTION_STENCIL = 3


def _central(a: torch.Tensor, axis: int, spacing: float) -> torch.Tensor:
    """First derivative along *axis* (1 = x, 0 = y), central interior."""
    d = torch.zeros_like(a)
    if axis == 1:
        d[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / (2.0 * spacing)
        d[:, 0] = (a[:, 1] - a[:, 0]) / spacing
        d[:, -1] = (a[:, -1] - a[:, -2]) / spacing
    else:
        d[1:-1, :] = (a[2:, :] - a[:-2, :]) / (2.0 * spacing)
        d[0, :] = (a[1, :] - a[0, :]) / spacing
        d[-1, :] = (a[-1, :] - a[-2, :]) / spacing
    return d


def _window_sum(alpha: torch.Tensor, half: int, axis: int) -> torch.Tensor:
    """Sum of *alpha* over a ``2*half+1`` window along *axis* (0 = y, 1 = x).

    The domain edges are padded by replication, so the sum saturates (instead
    of collapsing) where the window leaves the box; the corresponding height is
    then a clipped value, which is the standard height-function treatment of
    scan lines that miss the interface.
    """
    a = alpha if axis == 0 else alpha.T
    n = a.shape[0]
    padded = torch.cat([a[:1].repeat(half, 1), a, a[-1:].repeat(half, 1)], dim=0)
    total = torch.zeros_like(a)
    for k in range(2 * half + 1):
        total += padded[k : k + n]
    return total if axis == 0 else total.T


def height_function(
    alpha: torch.Tensor,
    spacing: float,
    axis: int,
    *,
    half: int = HEIGHT_FUNCTION_STENCIL,
    normal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Interface height sampled on every scan line of one direction.

    Parameters
    ----------
    alpha : (ny, nx) volume fraction (``1`` liquid, ``0`` gas).
    spacing : cell size along the scan direction (``dy`` for ``axis=0``).
    axis : ``0`` -> height measured in ``y`` on column scans (interface mostly
        horizontal); ``1`` -> height measured in ``x`` on row scans.
    half : half width of the summation window.
    normal : optional ``(ny, nx, 2)`` from a smoothed field, used to choose
        between the "liquid below/left" and "liquid above/right" branch.  When
        omitted it is built from *alpha* itself (fine for well resolved
        interfaces, ambiguous in pure-phase cells).

    Returns
    -------
    (ny, nx) tensor with the interface coordinate (in metres) for each scan
    line, clipped where the interface is outside the window.  The returned
    field is constant along the scan direction, so its derivatives along the
    scan lines are the derivatives of the interface shape.
    """
    ny, nx = alpha.shape
    if normal is None:
        n = _normal(alpha, 1.0, 1.0)
    else:
        n = normal
    comp = n[..., 1] if axis == 0 else n[..., 0]

    sums = _window_sum(alpha, half, axis)
    width = float(2 * half + 1)
    idx = torch.arange(ny if axis == 0 else nx, dtype=alpha.dtype, device=alpha.device)
    idx = idx[:, None] if axis == 0 else idx[None, :]
    base = (idx - half) * spacing
    # ``liquid on the low side of the interface`` (n_component > 0) -> the
    # interface sits at the top of the liquid column; otherwise the gas column
    # is below it and the interface sits at the top of the gas.
    lower = base + sums * spacing
    upper = base + (width - sums) * spacing
    return torch.where(comp > 0, lower, upper)


def _normal(alpha: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    gx = _central(alpha, 1, dx)
    gy = _central(alpha, 0, dy)
    mag = torch.sqrt(gx * gx + gy * gy).clamp_min(1e-300)
    return torch.stack([-gx / mag, -gy / mag], dim=-1)


def height_function_curvature(
    alpha: torch.Tensor,
    dx: float,
    dy: float,
    *,
    half: int = HEIGHT_FUNCTION_STENCIL,
    smoothing: int = 2,
) -> torch.Tensor:
    """Mean curvature ``kappa = div(n)`` of the interface in a VOF field.

    Second-order height-function estimator (Cummins et al. 2005; Popinet 2009).
    Returns a ``(ny, nx)`` tensor; pure-phase cells (``|grad(alpha)| ~ 0``) are
    set to zero, matching :func:`tensorfvm.two_phase_vof.interface_curvature`.

    ``smoothing`` is the number of ``[1/4, 1/2, 1/4]`` passes applied to a copy
    of the colour field used to choose the scan axis. A value of zero
    selects the axis from the unsmoothed field.
    """
    ny, nx = alpha.shape
    half = int(max(1, min(half, (min(ny, nx) - 1) // 2)))

    guide = alpha if smoothing <= 0 else smooth_alpha(alpha, int(smoothing))
    n = _normal(guide, dx, dy)
    nx_c = n[..., 0]
    ny_c = n[..., 1]

    # The graph is either the lower boundary plus the liquid column or the
    # upper boundary minus it. With a common orientation the corresponding
    # normal factor cancels this sign throughout the derivative stencil.
    hv = _window_sum(alpha, half, 0) * dy
    hv1 = _central(hv, 1, dx)
    hv2 = _central(hv1, 1, dx)
    k_v = -hv2 / (1.0 + hv1 * hv1) ** 1.5

    hh = _window_sum(alpha, half, 1) * dx
    hh1 = _central(hh, 0, dy)
    hh2 = _central(hh1, 0, dy)
    k_h = -hh2 / (1.0 + hh1 * hh1) ** 1.5

    kappa = torch.where(ny_c.abs() >= nx_c.abs(), k_v, k_h)

    mag = torch.hypot(_central(alpha, 1, dx), _central(alpha, 0, dy))
    scale = float(mag.max())
    if scale > 0.0:
        kappa = torch.where(mag > 1e-8 * scale, kappa, torch.zeros_like(kappa))
    return kappa
def adaptive_height_curvature(alpha, dx, dy, *, smoothing=3):
    """Use three neighbouring, single-interface heights or a smoothed div(n) fallback.

    Try the shortest complete, monotone column shared by all three heights.
    An interface crossing a column twice cannot define a graph in that window.
    """
    guide = smooth_alpha(alpha, smoothing)
    normal = _normal(guide, dx, dy)
    fallback = interface_curvature(guide, dx, dy)

    def graph(field, along, across):
        rows, cols = field.shape
        valid = torch.zeros_like(field, dtype=torch.bool)
        kappa = torch.zeros_like(field)
        if cols < 3:
            return kappa, valid
        for half in range(1, min(HEIGHT_FUNCTION_STENCIL, (rows-1)//2)+1):
            window = field.unfold(0, 2*half+1, 1)
            first, last = window[..., 0], window[..., -1]
            change = window.diff(dim=-1)
            tol = 1.e-10
            rising = (first <= tol) & (last >= 1.-tol) & (change.amin(-1) >= -tol)
            falling = (first >= 1.-tol) & (last <= tol) & (change.amax(-1) <= tol)
            consistent = (rising.unfold(1, 3, 1).all(-1) | falling.unfold(1, 3, 1).all(-1))
            slot = (slice(half, -half), slice(1, -1))
            use = consistent & ~valid[slot]
            heights = window.sum(-1)*along
            left, centre, right = heights[:, :-2], heights[:, 1:-1], heights[:, 2:]
            slope = (right-left)/(2.*across)
            curvature = -(right-2.*centre+left)/(across**2 * (1.+slope.square())**1.5)
            kappa[slot] = torch.where(use, curvature, kappa[slot])
            valid[slot] |= consistent
        return kappa, valid

    vertical, ok_y = graph(alpha, dy, dx)
    horizontal, ok_x = graph(alpha.T, dx, dy)
    # Equal-magnitude normals represent the crossing of two valid graph
    # orientations. Blend the two estimates continuously by normal strength.
    wy = normal[..., 1].square()*ok_y
    wx = normal[..., 0].square()*ok_x.T
    weight = wx+wy
    return torch.where(weight > 0., (wy*vertical + wx*horizontal.T)/weight.clamp_min(1.e-30),
                       fallback)
