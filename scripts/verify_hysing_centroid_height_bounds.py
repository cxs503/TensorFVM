"""Bound the Case 2 endpoint height achievable by changing only subcell geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, gas_centroid_height_bounds


def measure(reference_dir, assets):
    result = []
    references = list(records(reference_dir, 2))
    for method in ('curvature_length', 'curvature_resolved', 'resolved_elvira'):
        h = json.loads((assets/f'case2_{method}_history_24.json').read_bytes())
        if (h['case'], h['cpd'], h['time_s'][-1]) != (2, 24, 3.):
            raise ValueError('unexpected Case 2 endpoint')
        alpha = torch.tensor(h['terminal_liquid_fraction'], dtype=torch.float64)
        dy = .5 / h['cpd']
        low, high = gas_centroid_height_bounds(alpha, dy)
        center = h['observations'][-1]['centroid_y_m']
        if abs((low+high)/2-center) > 1e-12:
            raise ArithmeticError('bounds do not recover the archived center-sampled height')
        positions = {}
        for reconstruction in ('youngs', 'elvira'):
            r = bubble_metrics(alpha, dy, dy, compute_circularity=False,
                               subcell_reconstruction=reconstruction)['yc']
            if not low <= r <= high:
                raise ArithmeticError('PLIC centroid violates the fraction-only interval')
            positions[reconstruction] = r
        distances = {}
        for group, table, _, hashes in references:
            if hashes != h['files_sha256'][group] or not table[0,0] <= 3. <= table[-1,0]:
                raise ValueError('incompatible reference data')
            y = float(np.interp(3., table[:,0], table[:,3]))
            distances[group] = dict(reference_m=y, minimum_error_mm=1000*max(low-y, y-high, 0.))
        result.append(dict(method=method, lower_m=low, upper_m=high, centre_m=center,
                           halfwidth_mm=500*(high-low), reconstructed_m=positions, groups=distances))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('references', type=Path)
    p.add_argument('assets', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    run = measure(args.references, args.assets)
    if args.check_against:
        compare(run,json.loads(args.check_against.read_bytes()))
    print(json.dumps(run,indent=2,allow_nan=False))
