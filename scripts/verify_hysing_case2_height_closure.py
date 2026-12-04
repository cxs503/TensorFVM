"""Integrate Case 2 velocity on native clocks and close regional time budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_case1_height_budget import height_budget
from scripts.verify_hysing_featflow import records


def measure(directory, archive):
    rows = []
    references = list(records(directory, 2))
    for method in ('curvature_length', 'curvature_resolved', 'resolved_elvira'):
        name = f'case2_{method}_history_24.json'
        h = json.loads((archive/name).read_bytes())
        times = h['time_s']
        windows = (.01, 1., 2., 2.5, 3.)
        if (h['case'], h['cpd'], h['comparison_start_s'], times[-1]) != (2, 24, windows[0], windows[-1]):
            raise ValueError(f'unexpected archived interval for {name}')
        heights = [o['centroid_y_m'] for o in h['observations']]
        speeds = [o['rise_velocity_m_s'] for o in h['observations']]
        for group, table, _, hashes in references:
            if hashes != h['files_sha256'][group]:
                raise ValueError(f'unexpected reference files for {group}')
            terms = []
            for start, stop in zip(windows, windows[1:]):
                solver = height_budget(times, heights, speeds, start, stop)
                ref = height_budget(table[:, 0], table[:, 3], table[:, 4], start, stop)
                initial, integral, residual, end = 1000 * (solver - ref)
                terms.append(dict(start_s=start, end_s=stop, initial_mm=initial, speed_integral_mm=integral,
                                  solver_closure_mm=1000*solver[2], reference_closure_mm=1000*ref[2],
                                  closure_difference_mm=residual, endpoint_mm=end))
            initial = terms[0]['initial_mm']
            integral = sum(r['speed_integral_mm'] for r in terms)
            residual = sum(r['closure_difference_mm'] for r in terms)
            endpoint = 1000*h['errors'][group]['centroid_y_m']['terminal_signed']
            if not np.isclose(initial + integral + residual, endpoint, atol=1e-9, rtol=0.):
                raise ArithmeticError('window budgets do not reproduce the independent endpoint comparison')
            rows.append(dict(method=method, source_file=name, group=group, windows=terms, initial_mm=initial,
                             speed_integral_mm=integral, closure_difference_mm=residual, terminal_mm=endpoint))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = measure(args.references, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
