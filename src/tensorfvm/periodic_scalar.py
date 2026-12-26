"""Periodic finite volumes on a one-dimensional channel of unit section.

The caller owns the equation, boundary-consistent face model and stable
time-step bound. The integrator owns orientation, volume scaling, SSPRK2,
stage checks and a volume-weighted conservation ledger. No global registry
is changed. Only NumPy is needed to load this module directly.
"""
import operator

import numpy as np

__all__ = ["solve_periodic", "periodic_rate"]


def _vector(x, n, label):
    raw = np.asarray(x)
    if raw.shape != (n,) or raw.dtype.kind not in "fiu":
        raise ValueError(f"{label} must be a real vector of length {n}")
    data = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite {label}")
    return data


def _frozen(data):
    snapshot = data.copy()
    snapshot.flags.writeable = False
    return snapshot


def _geometry(mesh):
    n = operator.index(mesh["n"])
    if n < 2:
        raise ValueError("need at least two cells")
    volume = _vector(mesh["volumes"], n, "volumes").copy()
    if np.any(volume <= 0):
        raise ValueError("volumes must be positive")
    if "areas" in mesh and np.any(_vector(mesh["areas"], n+1, "areas") != 1.):
        raise ValueError("expected a unit-section channel")
    if "x_faces" in mesh:
        widths = np.diff(_vector(mesh["x_faces"], n+1, "x_faces"))
        if not np.allclose(widths, volume, rtol=1e-12, atol=0.):
            raise ValueError("face positions and volumes disagree")
    return volume


def _rate(face, volume):
    return (np.roll(face, 1) - face) / volume


def _advance(state, start, dt, stage, rate):
    if stage == 1:
        return state + dt * rate
    return (start + state + dt * rate) * .5


def periodic_rate(mesh, faces):
    """Net inflow per cell volume. Face i points from i to (i+1) mod N."""
    volume = _geometry(mesh)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return _rate(_vector(faces, len(volume), "faces"), volume)


def solve_periodic(mesh, initial, times, *, flux, max_dt, bounds=None,
                   limit=None, audit=None, max_steps=1_000_000):
    """Advance a scalar in FP64 on the mesh of build_1d_channel or equivalent.

    A FluxFunction-compatible object supplies family and flux(cell_averages).
    Each call returns exactly N right-face fluxes, including one seam flux.
    times[0] is the initial time. max_dt must respect the supplied operator.

    An optional limit(state, start, trial, faces, dt, stage) may return None
    or N replacement fluxes. It cannot directly replace cell averages.
    Optional audit(faces, rate) receives the final faces and their net rates
    once per stage. Both callbacks receive read-only snapshots. Bounds apply
    to every accepted stage and should already include any desired tolerance.
    Invalid inputs and budget exhaustion raise instead of returning a prefix.
    """
    volume = _geometry(mesh)
    n = len(volume)
    state = _vector(initial, n, "initial").copy()
    samples = np.asarray(times, dtype=np.float64)
    if (samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all()
            or np.any(np.diff(samples) <= 0)):
        raise ValueError("expected finite, strictly increasing output times")
    if np.ndim(max_dt) or np.asarray(max_dt).dtype.kind not in "fiu":
        raise ValueError("expected a scalar time step")
    max_dt = float(max_dt)
    if not np.isfinite(max_dt) or max_dt <= 0:
        raise ValueError("expected a positive finite step bound")
    budget = operator.index(max_steps)
    if budget <= 0:
        raise ValueError("expected a positive step budget")
    if (not isinstance(getattr(flux, "family", None), str) or not flux.family.strip()
            or not callable(getattr(flux, "flux", None))):
        raise TypeError("flux must supply a family name and flux(state)")
    if any(fn is not None and not callable(fn) for fn in (limit, audit)):
        raise TypeError("invalid stage callback")
    if bounds is not None:
        lo, hi = _vector(bounds, 2, "bounds")
        if lo > hi or state.min() < lo or state.max() > hi:
            raise ValueError("initial state outside bounds")

    history = [state.copy()]
    steps = limited = 0
    mass0 = float(volume @ state)
    if not np.isfinite(mass0):
        raise FloatingPointError("invalid initial mass")
    max_excess = None if bounds is None else 0.
    drift = 0.
    t = float(samples[0])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for target in map(float, samples[1:]):
            while t < target:
                if steps >= budget:
                    raise RuntimeError("periodic step budget exhausted")
                remaining = target - t
                dt = min(max_dt, remaining)
                if t + dt <= t:
                    raise FloatingPointError("time step cannot advance the clock")
                start = state
                for stage in (1, 2):
                    face = _vector(flux.flux(_frozen(state)), n, "faces")
                    rate = _rate(face, volume)
                    trial = _advance(state, start, dt, stage, rate)
                    if limit is not None:
                        replacement = limit(_frozen(state), _frozen(start), _frozen(trial),
                                            _frozen(face), dt, stage)
                        if replacement is not None:
                            face = _vector(replacement, n, "limited faces")
                            rate = _rate(face, volume)
                            trial = _advance(state, start, dt, stage, rate)
                            limited += 1
                    if not np.isfinite(trial).all():
                        raise FloatingPointError("non-finite stage")
                    if bounds is not None:
                        max_excess = max(max_excess, float(trial.max() - hi), float(lo - trial.min()))
                        if max_excess > 0.:
                            raise FloatingPointError("stage outside bounds")
                    if audit is not None:
                        audit(_frozen(face), _frozen(rate))
                    mass = float(volume @ trial)
                    if not np.isfinite(mass):
                        raise FloatingPointError("non-finite mass")
                    drift = max(drift, abs(mass - mass0))
                    state = trial
                steps += 1
                t = target if dt == remaining else t + dt
            history.append(state.copy())
    return np.stack(history), dict(family=flux.family, steps=steps, limited_stages=limited,
                                   mass_drift=drift, bound_excess=max_excess)
