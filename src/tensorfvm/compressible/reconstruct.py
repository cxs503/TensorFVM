"""Slope limiting and the MUSCL-Hancock predictor (van Leer 1979; Toro ch. 14).

The compressible surface uses a single reconstruction path: primitive-variable
slopes with a TVD limiter, a half-time Hancock predictor that advances each cell
by ``dt/2`` using the flux difference of its own two reconstructed face values,
and then a second pass of the limited slopes on the predicted cell average.

The result is TVD across shocks and second order in space and time for smooth
flow **in the volume-averaged (L1) sense only**.  Every TVD limiter suppresses
the slope of a cell whose data carries a local extremum, so the reconstruction
degenerates there and the *pointwise* (L-inf) order of this formally second-order
scheme falls below two at smooth extrema (van Leer 1979; LeVeque 2002 §6.13).
Both numbers are measured, not asserted, in
:mod:`tensorfvm.verification.limiter_barrier`: on the periodic entropy wave the
unlimited centred slope (``limiter="none"``) recovers order 2 under either norm,
while every TVD limiter keeps L1 order near 2 and is read at L-inf order ~1.2-1.4,
with a pointwise error one to two orders of magnitude above the unlimited scheme
and the gap still widening under refinement.
"""

from __future__ import annotations

import torch
from ..registry import capability

__all__ = ["minmod", "vanleer", "mc", "superbee", "none", "LIMITERS", "limited_slope"]


@capability('fvm.compressible.slope_limiter',
            kind='compressible',
            maturity='developing',
            test_path='tests/test_sod1978_convergence.py',
            wired=True,
            tested=True,
            verified=False,
            evidence={'grade': 'MECHANICS', 'docs': 0})
def minmod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Minmod limiter: most diffusive of the TVD family, most robust."""
    return torch.where(
        ((a > 0) & (b > 0)) | ((a < 0) & (b < 0)),
        torch.where(a.abs() < b.abs(), a, b),
        torch.zeros_like(a),
    )


# Dynamo's direct tracing of this custom JVP can lose the analytic AD rule.
# Keep the pure tensor Function opaque to Dynamo only; AOT still traces it.
# Fullgraph CPU oracle tests cover eager/aot_eager, not Inductor or CUDA.
@torch.compiler.allow_in_graph
class _VanLeer(torch.autograd.Function):
    """Stable harmonic mean and its analytic first derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(a, b):
        same_sign = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
        safe_a = torch.where(same_sign, a, torch.ones_like(a))
        safe_b = torch.where(same_sign, b, torch.ones_like(b))
        a_smaller = safe_a.abs() <= safe_b.abs()
        small = torch.where(a_smaller, safe_a, safe_b)
        large = torch.where(a_smaller, safe_b, safe_a)
        # Scale tiny pairs before rounding the final harmonic mean.
        info = torch.finfo(large.dtype)
        scale = torch.where(large.abs() < 2 * info.tiny,
                            torch.full_like(large, 2 / info.eps),
                            torch.ones_like(large))
        small, large = small * scale, large * scale
        ratio = small / large
        value = (small + small * ((1.0 - ratio) / (1.0 + ratio))) / scale
        return torch.where(same_sign, value, torch.zeros_like(value))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def _partials(a, b):
        same_sign = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
        safe_a = torch.where(same_sign, a, torch.ones_like(a))
        safe_b = torch.where(same_sign, b, torch.ones_like(b))
        a_smaller = safe_a.abs() <= safe_b.abs()
        small = torch.where(a_smaller, safe_a, safe_b)
        large = torch.where(a_smaller, safe_b, safe_a)
        # Scale tiny pairs before dividing: the first partials are invariant
        # to common scaling, but the ratio's reverse pass otherwise can
        # overflow even when the final second partial is representable.
        info = torch.finfo(large.dtype)
        scale = torch.where(large.abs() < 2 * info.tiny,
                            torch.full_like(large, 2 / info.eps),
                            torch.ones_like(large))
        ratio = (small * scale) / (large * scale)
        # dH/dsmall = 2/(1+r)^2; dH/dlarge = 2*(r/(1+r))^2.
        inv = 1 / (1 + ratio)
        ds, dl = 2 * inv.square(), 2 * (ratio * inv).square()
        da = torch.where(a_smaller, ds, dl)
        db = torch.where(a_smaller, dl, ds)
        return (torch.where(same_sign, da, torch.zeros_like(da)),
                torch.where(same_sign, db, torch.zeros_like(db)))

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        da, db = _VanLeer._partials(a, b)
        return ((grad_output * da).sum_to_size(a.shape),
                (grad_output * db).sum_to_size(b.shape))

    @staticmethod
    def jvp(ctx, a_t, b_t):
        a, b = ctx.saved_tensors
        da, db = _VanLeer._partials(a, b)
        return da * a_t + db * b_t


def vanleer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """van Leer harmonic limiter with finite analytic gradients at tiny slopes."""
    return _VanLeer.apply(a, b)


def _centered_slope(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Average finite slopes without overflowing the sum or losing tiny halves."""
    total = a + b
    return torch.where(torch.isinf(total), 0.5 * a + 0.5 * b, 0.5 * total)


def mc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Monotonized-central limiter: sharpest of the three, still TVD."""
    centered = _centered_slope(a, b)
    lim = torch.minimum(2.0 * a.abs(), 2.0 * b.abs())
    lim = torch.minimum(lim, centered.abs())
    same_sign = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
    return torch.where(same_sign, torch.sign(centered) * lim, torch.zeros_like(a))


def superbee(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Superbee limiter (Roe 1986): the least diffusive member of the TVD family.

    ``phi(r) = max(0, min(2r, 1), min(r, 2))`` written on the two slopes
    directly: ``maxmod(minmod(2a, b), minmod(a, 2b))``.
    """
    s1 = minmod(2.0 * a, b)
    s2 = minmod(a, 2.0 * b)
    return torch.where(s1.abs() >= s2.abs(), s1, s2)


def none(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """No limiting: the centred (unlimited) slope ``(a + b)/2``.

    This is *not* a TVD limiter -- it is the second-order baseline the limiters
    are measured against.  Selecting it makes the reconstruction formally second
    order on smooth flow (and oscillatory across shocks), which is what an
    order-of-accuracy study needs in order to separate a limiter's accuracy loss
    from a truncation error in the flux or the time integrator.
    """
    return _centered_slope(a, b)


LIMITERS = {
    "minmod": minmod,
    "vanleer": vanleer,
    "mc": mc,
    "superbee": superbee,
    "none": none,
}


def limited_slope(q: torch.Tensor, axis: int, limiter: str = "mc") -> torch.Tensor:
    """Limited slope along ``axis`` of a padded cell-centred field.

    ``q`` must carry at least two ghost cells on each side along ``axis``; the
    returned tensor has the same shape and is zero at the two outermost layers
    (which never enter an interior face stencil).  Slicing is used instead of
    ``roll`` so no wraparound copy is made per call.
    """
    if limiter not in LIMITERS:
        raise ValueError(f"unknown limiter {limiter!r}; choose from {sorted(LIMITERS)}")
    lim = LIMITERS[limiter]
    slope = torch.zeros_like(q)
    if axis == 0:
        fwd = q[2:, :] - q[1:-1, :]
        bwd = q[1:-1, :] - q[:-2, :]
        slope[1:-1, :] = lim(fwd, bwd)
    elif axis == 1:
        fwd = q[:, 2:] - q[:, 1:-1]
        bwd = q[:, 1:-1] - q[:, :-2]
        slope[:, 1:-1] = lim(fwd, bwd)
    else:
        raise ValueError("axis must be 0 or 1")
    return slope