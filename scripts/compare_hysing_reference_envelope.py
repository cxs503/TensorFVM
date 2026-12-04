"""Measure time and distance outside the instantaneous range of three published trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records, SOURCE


def positive_intervals(knots, gaps):
    """Integrate the positive part of the minimum of piecewise-linear gaps exactly."""
    duration = area = peak = 0.
    for i, dt in enumerate(np.diff(knots)):
        left, right = gaps[:, i], gaps[:, i + 1]
        if np.any((left <= 0) & (right <= 0)):
            continue
        cuts = [0., 1.]
        # A change of sign opens/closes the interval; a crossing exchanges the closest group.
        pairs = [(a, b) for a, b in zip(left, right)]
        pairs.extend((left[j]-left[k], right[j]-right[k])
                     for j in range(len(left)) for k in range(j))
        for a, b in pairs:
            if a * b < 0:
                cuts.append(a / (a - b))
        cuts = np.unique(cuts)
        values = np.min(left[:, None] + (right-left)[:, None] * cuts, axis=0)
        widths = dt * np.diff(cuts)
        active = .5 * (values[:-1] + values[1:]) > 0
        duration += float(np.sum(widths[active]))
        clipped = np.maximum(0., values)
        area += float(np.sum(widths * .5 * (clipped[:-1]+clipped[1:])))
        peak = max(peak, float(max(clipped)))
    return dict(time_s=duration, integrated_gap=area, maximum_gap=peak)


def measure(root, histories):
    runs = []
    for h in histories:
        refs = list(records(root, h['case']))
        start, end = h['comparison_start_s'], h['time_s'][-1]
        times = np.asarray(h['time_s'])
        if not times[0] <= start < end or not np.all(np.diff(times) > 0):
            raise ValueError("invalid solver interval")
        for group, table, _, hashes in refs:
            if hashes != h['files_sha256'][group] or not table[0,0] <= start < end <= table[-1,0]:
                raise ValueError("independent reference interval or digest mismatch")
        grid = np.unique(np.concatenate(([start, end], times, *(table[:,0] for _,table,_,_ in refs))))
        grid = grid[(grid >= start) & (grid <= end)]
        metrics = {}
        for col, key in ((4, 'rise_velocity_m_s'), (3, 'centroid_y_m'), (2, 'circularity')):
            actual = np.interp(grid, times, [row[key] for row in h['observations']])
            gaps = np.array([actual - np.interp(grid, table[:,0], table[:,col]) for _,table,_,_ in refs])
            high, low = positive_intervals(grid, gaps), positive_intervals(grid, -gaps)
            metrics[key] = dict(above=high, below=low, fraction_outside=(high['time_s']+low['time_s'])/(end-start))
        runs.append(dict(case=h['case'], cells_per_diameter=h['cpd'],
                         observation_reconstruction=h.get('observation_reconstruction', 'cell_centre'),
                         interval_s=[start,end], files_sha256=h['files_sha256'], fields=metrics))
    return dict(source=SOURCE, runs=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references', type=Path)
    parser.add_argument('histories', type=Path, nargs='+')
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = measure(args.references, [json.loads(p.read_bytes()) for p in args.histories])
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
