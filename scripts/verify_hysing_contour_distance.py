"""Measure directed distances between the numerical and independent Hysing interfaces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import interface_contours
if __package__:
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_reference_grid import cell_fractions, reference_traces
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_reference_grid import cell_fractions, reference_traces
    from verify_hysing_units import make_hysing_solver


def directed_distance(source, target, spacing):
    """Arc-averaged and maximum Euclidean distance to a union of target polylines."""
    if not np.isfinite(spacing) or spacing <= 0.:
        raise ValueError("spacing must be finite and positive")
    segments = np.concatenate([np.stack((line[:-1], line[1:]), axis=1) for line in target])
    vec = segments[:, 1]-segments[:, 0]
    square = np.einsum("ij,ij->i", vec, vec)
    keep = square > 0.
    if not np.any(keep):
        raise ValueError("target has no nonzero segment")
    origin, vec, square = segments[keep, 0], vec[keep], square[keep]
    reports = []
    for line in source:
        edges = np.diff(line, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        counts = np.ceil(lengths/spacing).astype(int)
        if not np.any(counts):
            raise ValueError("source trace has no nonzero segment")
        active = counts > 0
        lengths, counts = lengths[active], counts[active]
        start = np.repeat(line[:-1][active], counts, axis=0)
        offsets = np.arange(len(start))-np.repeat(counts.cumsum()-counts, counts)
        points = start + np.repeat(edges[active]/counts[:, None], counts, axis=0)*(offsets[:, None]+.5)
        weights = np.repeat(lengths/counts, counts)
        squared = np.empty(len(points))
        for i in range(0, len(points), 64):
            delta = points[i:i+64, None, :]-origin
            t = (np.einsum("bsi,si->bs", delta, vec)/square).clip(0., 1.)
            diff = delta-t[:, :, None]*vec
            squared[i:i+64] = np.einsum("bsi,bsi->bs", diff, diff).min(axis=1)
        distances = np.sqrt(squared)
        j = int(distances.argmax())
        # Distance to a closed set is 1-Lipschitz along each source segment.
        reports.append(dict(length_m=float(weights.sum()), mean_m=float(np.average(distances, weights=weights)),
                            maximum_m=float(distances[j]), maximum_upper_m=float((distances+.5*weights).max()),
                            farthest_sample_xy_m=points[j].tolist()))
    return dict(mean_m=float(np.average([r["mean_m"] for r in reports], weights=[r["length_m"] for r in reports])),
                maximum_m=max(r["maximum_m"] for r in reports),
                maximum_upper_m=max(r["maximum_upper_m"] for r in reports), traces=reports)


def compare(alpha, dx, dy, checkout, spacing=.0005):
    numerical = interface_contours(alpha, dx, dy)
    out = {}
    for group, reference, traces in reference_traces(checkout):
        lines = [np.asarray(trace + trace[:1]) for trace in traces]
        ny, nx = alpha.shape
        projected = 1.-cell_fractions(traces, nx, ny, dx, dy)
        sampled = interface_contours(projected, dx, dy)
        out[group] = dict(source=reference["source"], reference_to_solver=directed_distance(lines, numerical, spacing),
                          solver_to_reference=directed_distance(numerical, lines, spacing),
                          reference_to_own_grid_contour=directed_distance(lines, sampled, spacing))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--spacing", type=float, default=.0005)
    args = parser.parse_args()
    runs = {}
    for n in args.cpd:
        solver = make_hysing_solver(2, n, "plic", mass_momentum=True, harmonic_vertex=True,
                                    conservative_stress=True, pressure_preconditioner="amg")
        advance(solver, 3.)
        runs[n] = compare(solver.alpha, solver.dx, solver.dy, args.checkout, args.spacing)
    print(json.dumps(dict(spacing_m=args.spacing, runs=runs), indent=2, allow_nan=False))
