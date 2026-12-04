"""Integrate Hysing Case 2 speed error outside the three published histories."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import SOURCE, records
else:
    from verify_hysing_featflow import SOURCE, records


def envelope(solver, references, start, end):
    """Compare piecewise-linear speeds on a window, splitting at every interior crossing."""
    curves = [solver, *references.values()]
    if len(references) != 3 or not start < end:
        raise ValueError("expected three reference curves and a positive window")
    for t, v in curves:
        if (t.ndim != 1 or t.shape != v.shape or len(t) < 2 or not t[0] <= start < end <= t[-1]
                or np.any(np.diff(t) <= 0) or not np.isfinite(t).all() or not np.isfinite(v).all()):
            raise ValueError("each curve must be finite and bracket the complete interval")
    grid = np.unique(np.concatenate(([start, end], *[t[(start < t) & (t < end)] for t, _ in curves])))
    values = np.array([np.interp(grid, t, v) for t, v in curves])
    cuts = [grid]
    for i, j in combinations(range(len(curves)), 2):
        gap = values[i] - values[j]
        a, b = gap[:-1], gap[1:]
        crossing = ((a < 0) & (b > 0)) | ((a > 0) & (b < 0))
        cuts.append(grid[:-1][crossing] + np.diff(grid)[crossing] * a[crossing] / (a[crossing] - b[crossing]))
    knots = np.unique(np.concatenate(cuts))
    u, *external = [np.interp(knots, t, v) for t, v in curves]
    external = np.asarray(external)
    dt = np.diff(knots)
    duration = end - start

    def mean_square(values):
        a, b = values[:-1], values[1:]
        return float(np.dot(dt, (a*a + a*b + b*b)/3) / duration)

    lower, upper = external.min(axis=0), external.max(axis=0)
    below = np.maximum(lower - u, 0.)
    above = np.maximum(u - upper, 0.)
    # Midpoints of the split pieces decide strict inequalities, including
    # ties lasting an entire segment.
    mid = (u[:-1] + u[1:])/2
    midrefs = (external[:, :-1] + external[:, 1:])/2
    under, over = mid < midrefs.min(axis=0), mid > midrefs.max(axis=0)
    mean_ref = external.mean(axis=0)
    consensus_ms = mean_square(u - mean_ref)
    spread_ms = np.mean([mean_square(v - mean_ref) for v in external])
    ms = {key:mean_square(u-v) for key,v in zip(references, external)}
    np.testing.assert_allclose(np.mean(list(ms.values())), consensus_ms + spread_ms, rtol=1e-12, atol=1e-22)
    return dict(window_s=[start,end], below_all_s=float(dt[under].sum()), above_all_s=float(dt[over].sum()),
                inside_including_ties_s=float(dt[~(under | over)].sum()),
                outside_envelope_rms_mm_s=1000*np.sqrt(mean_square(below) + mean_square(above)),
                max_below_mm_s=float(1000*below.max()), max_above_mm_s=float(1000*above.max()),
                consensus_rms_mm_s=1000*np.sqrt(consensus_ms), reference_spread_rms_mm_s=1000*np.sqrt(spread_ms),
                reference_rms_mm_s={k:1000*np.sqrt(v) for k,v in ms.items()})


def verify(root, histories):
    curves, hashes = {}, {}
    for group, history, _, digest in records(root, 2):
        t, v = history[:, 0], history[:, 4]
        if t[0] > 0:
            t, v = np.r_[0., t], np.r_[0., v]
        curves[group] = (t, v)
        hashes[group] = digest
    result = []
    for path in histories:
        raw = path.read_bytes()
        run = json.loads(raw)
        if run["case"] != 2 or run["files_sha256"] != hashes:
            raise ValueError("the trajectory must use the same Case 2 reference files")
        solver = np.asarray(run["time_s"]), np.array([r["rise_velocity_m_s"] for r in run["observations"]])
        result.append(dict(history=path.name, history_sha256=hashlib.sha256(raw).hexdigest(),
                           cells_per_diameter=run["cpd"],
                           windows=[envelope(solver,curves,start,end) for start,end in [(0.,1.5),(1.5,3.)]]))
    return dict(reference_source=SOURCE, reference_sha256=hashes, runs=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference_dir", type=Path)
    p.add_argument("histories", nargs="+", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.reference_dir, args.histories), indent=2, allow_nan=False))
