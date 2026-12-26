"""FP64 finite volumes for a periodic scalar on a uniform rectangular mesh.

This NumPy-only module can also be loaded directly without bootstrapping
the full package. It follows the 1-D periodic solver's time and flux contract.
"""
import operator

import numpy as np

__all__ = ["periodic_rate_2d", "solve_periodic_2d"]


def _positive(value, label):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a real scalar")
    x = float(a)
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return x


def _real(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be real")
    x = np.asarray(a, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite {label}")
    return x


def _field(value, label, shape=None):
    a = _real(value, label)
    if a.ndim != 2 or min(a.shape) < 2 or (shape is not None and a.shape != shape):
        raise ValueError(f"{label} must be a cell-shaped array (ny, nx), ny and nx >= 2")
    return a


def _snapshot(field):
    a = field.copy()
    a.flags.writeable = False
    return a


def _rate(fx, fy, dx, dy):
    return ((np.roll(fx, 1, axis=1) - fx) / dx
            + (np.roll(fy, 1, axis=0) - fy) / dy)


def periodic_rate_2d(fx, fy, *, dx, dy):
    """Net inflow per cell area from right and upper face flux densities.

    Positive x points along axis 1 and positive y along axis 0. The last
    column of fx and last row of fy each contain the unique seam flux.
    Do not multiply by face length or include an extra boundary face.
    """
    x = _field(fx, "fx")
    y = _field(fy, "fy", x.shape)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return _rate(x, y, _positive(dx, "dx"), _positive(dy, "dy"))


def solve_periodic_2d(initial, times, *, dx, dy, flux, max_dt, bounds=None,
                      audit=None, max_steps=1_000_000):
    """Advance cell averages with an unsplit, two-stage SSPRK2 update.

    Supply a FluxFunction-compatible object with a family name and a
    flux(state) method that returns (fx, fy) as in periodic_rate_2d. The
    caller chooses a stable max_dt accounting for both axes. Output shape
    is (len(times), ny, nx), with the initial state recorded at times[0].
    Optional bounds are inclusive at each stage. An invalid stage raises,
    without clipping, retrying or returning partial output.

    audit(fx, fy, rate) receives read-only copies at every accepted stage.
    The mass diagnostic is the largest absolute change in the area integral
    over all stages. No time-step or physical accuracy is inferred from it.
    """
    dx, dy = _positive(dx, "dx"), _positive(dy, "dy")
    area = _positive(dx * dy, "cell area")
    max_dt = _positive(max_dt, "max_dt")
    state = _field(initial, "initial").copy()
    samples = _real(times, "times").copy()
    if samples.ndim != 1 or not samples.size or np.any(samples[1:] <= samples[:-1]):
        raise ValueError("expected strictly increasing output times")
    if isinstance(max_steps, (bool, np.bool_)) or operator.index(max_steps) <= 0:
        raise ValueError("expected a positive integer step budget")
    budget = operator.index(max_steps)
    family = getattr(flux, "family", None)
    if not isinstance(family, str) or not family.strip() or not callable(getattr(flux, "flux", None)):
        raise TypeError("flux must supply a family name and flux(state)")
    if audit is not None and not callable(audit):
        raise TypeError("expected a callable audit")
    if bounds is not None:
        limits = _real(bounds, "bounds")
        if limits.shape != (2,):
            raise ValueError("expected two bounds")
        lo, hi = limits
        if lo > hi or state.min() < lo or state.max() > hi:
            raise ValueError("initial state outside bounds")

    history = [state]
    steps = 0
    excess = None if bounds is None else 0.
    drift = 0.
    t = float(samples[0])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mass0 = area * state.sum()
        for target in map(float, samples[1:]):
            # Anchor full steps at each output to avoid an extra residual
            # step from accumulated clock round-off (e.g. ten steps of 0.1).
            anchor, count = t, 0
            while t < target:
                if steps >= budget:
                    raise RuntimeError("periodic step budget exhausted")
                remaining = target - t
                dt = min(max_dt, remaining)
                count += 1
                clock = target if dt == remaining else min(target, anchor + count * max_dt)
                if clock <= t:
                    raise FloatingPointError("time step cannot advance the clock")
                start = state
                for stage in (1, 2):
                    pair = flux.flux(_snapshot(state))
                    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                        raise ValueError("expected right and upper face arrays")
                    fx = _field(pair[0], "fx", state.shape)
                    fy = _field(pair[1], "fy", state.shape)
                    rate = _rate(fx, fy, dx, dy)
                    trial = (state + dt * rate if stage == 1
                             else (start + state + dt * rate) * .5)
                    if not np.isfinite(trial).all():
                        raise FloatingPointError("non-finite stage")
                    if bounds is not None:
                        excess = max(excess, float(trial.max() - hi), float(lo - trial.min()))
                        if excess > 0.:
                            raise FloatingPointError("stage outside bounds")
                    drift = max(drift, float(abs(area * trial.sum() - mass0)))
                    if audit is not None:
                        audit(_snapshot(fx), _snapshot(fy), _snapshot(rate))
                    state = trial
                t = clock
                steps += 1
            history.append(state)
    return np.stack(history), dict(family=family, steps=steps, mass_drift=drift,
                                   bound_excess=excess)
