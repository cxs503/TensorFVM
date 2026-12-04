"""Measure full-window Weber number integrals and threshold durations for Hysing Case 2."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import records, SOURCE
else:
    from verify_hysing_featflow import records, SOURCE


def measure(time, velocity, *, duration=3., coefficient=500./1.96, thresholds=(1., 15.)):
    """Integrate piecewise-linear signed velocity squared, clipping both time endpoints."""
    time, velocity = np.asarray(time), np.asarray(velocity)
    if (time.ndim != 1 or time.shape != velocity.shape or len(time) < 2
            or not np.isfinite(time).all() or not np.isfinite(velocity).all()
            or not np.all(np.diff(time) > 0.) or not time[0] <= 0 < duration <= time[-1]):
        raise ValueError("expected finite increasing history bracketing the whole physical window")
    grid = np.r_[0., time[(time > 0) & (time < duration)], duration]
    u = np.interp(grid, time, velocity)
    left, right = u[:-1], u[1:]
    dt = np.diff(grid)
    integral = coefficient * np.dot(dt, (left**2 + left*right + right**2) / 3)
    # Two-point Gauss quadrature is independently exact for a quadratic on each segment.
    mid, shift = (left + right)/2, (right - left)/(2*np.sqrt(3))
    gauss = coefficient * np.dot(dt, ((mid-shift)**2 + (mid+shift)**2)/2)
    np.testing.assert_allclose(integral, gauss, rtol=3e-15)
    times_above = {}
    intervals = {}
    for level in thresholds:
        bound = np.sqrt(level / coefficient)
        # Measure both tails, including a sign change that crosses the band twice.
        total = 0.
        first, last = np.inf, -np.inf
        for sign in (-1, 1):
            a, b = sign*left, sign*right
            full = (a > bound) & (b > bound)
            crosses = (a > bound) ^ (b > bound)
            fraction = (np.maximum(a[crosses], b[crosses]) - bound) / np.abs(b[crosses] - a[crosses])
            total += dt[full].sum() + np.dot(dt[crosses], fraction)
            active = (a > bound) | (b > bound)
            if np.any(active):
                # For each sign only the first and last active segments
                # determine the outside endpoints of all exceedance periods.
                i, j = np.flatnonzero(active)[[0, -1]]
                enter = grid[i] if a[i] > bound else grid[i] + dt[i]*(bound-a[i])/(b[i]-a[i])
                leave = grid[j+1] if b[j] > bound else grid[j] + dt[j]*(bound-a[j])/(b[j]-a[j])
                first, last = min(first, enter), max(last, leave)
        times_above[f"{level:g}"] = float(total)
        intervals[f"{level:g}"] = [float(first), float(last)] if first <= last else None
    peak = int(np.argmax(np.abs(u)))
    return dict(weber_time_integral_s=float(integral), mean_weber=float(integral/duration),
                peak_weber=float(coefficient*u[peak]**2), peak_time_s=float(grid[peak]),
                seconds_strictly_above=times_above, first_entry_last_exit_s=intervals)


def verify(root, histories):
    groups = {}
    hashes = {}
    for name, history, _, digests in records(root, 2):
        t, u = history[:, 0], history[:, 4]
        # Two groups start at their first positive timestep. The benchmark
        # prescribes an exactly stationary initial bubble for all three.
        if t[0] > 0:
            t, u = np.r_[0., t], np.r_[0., u]
        groups[name] = measure(t, u)
        groups[name]["first_published_time_s"] = float(history[0, 0])
        hashes.update(digests)
    runs = []
    for path in histories:
        raw = path.read_bytes()
        history = json.loads(raw)
        if history["case"] != 2:
            raise ValueError("the configured physical Weber coefficient requires Case 2")
        output = measure(history["time_s"], [s["rise_velocity_m_s"] for s in history["observations"]])
        delta = {name: dict(mean_weber=output["mean_weber"]-reference["mean_weber"],
                            seconds_above_15=output["seconds_strictly_above"]["15"]-reference["seconds_strictly_above"]["15"])
                 for name, reference in groups.items()}
        runs.append(dict(cells_per_diameter=history["cpd"], filename=path.name,
                         sha256=hashlib.sha256(raw).hexdigest(), measured=output, signed_errors=delta))
    return dict(reference_source=SOURCE, source_sha256=hashes, reference=groups, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("histories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(verify(args.reference_dir, args.histories), indent=2, allow_nan=False))
