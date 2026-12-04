"""Bound the vertical transport that subcell gas rearrangement cannot eliminate."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.hysing_vertical_transport import vertical_transport_bounds
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import cell_fractions


def measure(directory, assets):
    results = []
    n = 24
    h = .5/n
    fine = 128
    for group, _, traces, hashes in records(directory, 2):
        # With one metre across a single column, fraction times fine-bin
        # height gives the exact polygon area within that horizontal slice.
        mass = cell_fractions(traces, 1, 4*n*fine, 1., h/fine)[:,0] * h/fine
        coarse = mass.reshape(-1, 2).sum(axis=1)
        for method in ('curvature_length', 'curvature_resolved', 'resolved_elvira'):
            history = json.loads((assets/f'case2_{method}_history_24.json').read_bytes())
            gas = 1. - np.array(history['terminal_liquid_fraction'])
            if (history['case'],history['time_s'][-1],gas.shape) != (2,3.,(4*n,2*n)) or history['files_sha256'][group] != hashes:
                raise ValueError('incompatible terminal gas field or reference')
            broad = vertical_transport_bounds(gas, coarse, h, fine//2)
            narrow = vertical_transport_bounds(gas, mass, h, fine)
            if not (broad['minimum_lower_m'] <= narrow['minimum_lower_m'] + 1e-13
                    and narrow['minimum_lower_m'] <= narrow['uniform_upper_m']
                    and narrow['uniform_upper_m'] <= broad['uniform_upper_m'] + 1e-13):
                raise ArithmeticError('nested transport bounds failed')
            results.append(dict(method=method,group=group,reference_area_m2=float(mass.sum()),
                                solver_area_m2=float(gas.sum()*h*h),subdivisions=fine,
                                coarse=broad,fine=narrow))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('references', type=Path)
    p.add_argument('assets', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    rows = measure(args.references, args.assets)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
