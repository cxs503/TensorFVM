"""Compare VOF curvature against integrated turns of the original TP2D satellite polygon."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from tensorfvm.two_phase_curvature import adaptive_height_curvature

if __package__:
    from .verify_hysing_featflow import (
        SOURCE,
        tp2d_left_satellite,
    )
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import (
        SOURCE,
        tp2d_left_satellite,
    )
    from verify_hysing_reference_grid import polygon_cell_moments


def polygon_arc_measures(points, n):
    """Accumulate exact segment lengths and signed turning in unit grid coordinates."""
    points = np.asarray(points)
    points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    tangent = segments / lengths[:, None]
    prev = np.roll(tangent, 1, axis=0)
    turns = np.arctan2(
        prev[:, 0] * tangent[:, 1] - prev[:, 1] * tangent[:, 0],
        (prev * tangent).sum(axis=1),
    )
    turns *= np.sign(turns.sum())
    arc, point_turn, spread_turn = np.zeros((3, n, n))
    indices = np.floor(points).astype(int)
    np.add.at(point_turn, (indices[:, 1], indices[:, 0]), turns)
    # The second reference spreads each vertex turn on its two adjoining half-edges.
    density = 2 * turns / (lengths + np.roll(lengths, 1))
    for i, (origin, delta, length) in enumerate(zip(points, segments, lengths)):
        cuts = [0.0, 0.5, 1.0]
        for x, d in zip(origin, delta):
            if d:
                a, b = sorted((x, x + d))
                crossings = (np.arange(math.floor(a) + 1, math.ceil(b)) - x) / d
                cuts.extend(crossings[(crossings > 0.0) & (crossings < 1.0)])
        cuts = np.unique(cuts)
        mid = (cuts[1:] + cuts[:-1]) * 0.5
        cells = np.floor(origin + mid[:, None] * delta).astype(int)
        ids = (cells[:, 1], cells[:, 0])
        ds = np.diff(cuts) * length
        np.add.at(arc, ids, ds)
        np.add.at(
            spread_turn,
            ids,
            ds * np.where(mid < 0.5, density[i], density[(i + 1) % len(points)]),
        )
    return arc, point_turn, spread_turn


def measure(path, resolutions, *, weighted_frame=False):
    polygon, target, hashes = tp2d_left_satellite(path)
    polygon = polygon - [target["centroid_x_m"], target["centroid_y_m"]]
    runs = []
    for cpd in resolutions:
        h = 0.5 / cpd
        n = 2 * math.ceil(np.abs(polygon).max() / h + 4)
        for shift in (0.0, 0.25, 0.5):
            points = polygon / h + n / 2 + shift
            arc, turn, spread = polygon_arc_measures(points, n)
            gas, _ = polygon_cell_moments([points], n, n, 1.0, 1.0)
            denominator = np.abs(spread).sum()
            methods = {}
            names = (
                "height_facet",
                "height_variational",
                "height_parabola",
                "height_bracketed",
            )
            if weighted_frame:
                names += ("height_weighted_parabola",)
            for method in names:
                k = adaptive_height_curvature(
                    1.0 - gas,
                    h,
                    h,
                    facet_fallback=True,
                    variational=method == "height_variational",
                    weighted_frame=method == "height_weighted_parabola",
                    bracketed=method == "height_bracketed",
                    parabola_fallback=method == "height_parabola",
                ).numpy()
                predicted = -arc * h * k
                methods[method] = dict(
                    signed_total_rad=float(predicted.sum()),
                    spread_l1_rad=float(abs(predicted - spread).sum()),
                    vertex_l1_rad=float(abs(predicted - turn).sum()),
                )
            runs.append(
                dict(
                    cpd=cpd,
                    shift_cells=shift,
                    perimeter_m=float(arc.sum() * h),
                    polygon_total_rad=float(turn.sum()),
                    spread_total_rad=float(spread.sum()),
                    spread_absolute_rad=float(denominator),
                    reference_difference_l1_rad=float(abs(turn - spread).sum()),
                    methods=methods,
                )
            )
    return dict(source=SOURCE, files_sha256=hashes, satellite=target, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--weighted-frame", action="store_true", help="include the length-weighted parabolic reconstruction")
    args = parser.parse_args()
    if any(n < 1 for n in args.cpd):
        parser.error("resolutions must be positive")
    print(
        json.dumps(measure(args.native_directory, args.cpd, weighted_frame=args.weighted_frame), indent=2, allow_nan=False)
    )
