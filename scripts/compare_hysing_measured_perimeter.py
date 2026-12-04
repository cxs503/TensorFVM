"""Compare Case 1 terminal PLIC perimeter and its pure-cell tolerance with reference controls."""
import argparse
import json
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.vof_plic import gas_interface_perimeter, reconstruct


def measure(controls, histories):
    rows = []
    for history in histories:
        n = history['cpd']
        if history['case'] != 1 or history['time_s'][-1] != 3. or history['files_sha256'] != controls['files_sha256']:
            raise ValueError("expected Case 1 at three seconds with the same independent references")
        ref, = [r['controls'] for r in controls['rows'] if r['cells_per_diameter'] == n]
        h = .5/n
        alpha = torch.as_tensor(history['terminal_liquid_fraction'], dtype=torch.float64)
        if alpha.shape != (4*n, 2*n):
            raise ValueError("expected the full square-cell tank")
        data = []
        for tolerance in (0., 1.e-14, 1.e-12):
            plane = reconstruct(alpha, method='elvira', plane_tolerance=tolerance)
            facets, seams = map(float, gas_interface_perimeter(alpha, *plane, h, h))
            total = facets + seams
            data.append(dict(plane_tolerance=tolerance, facets_m=facets, seams_m=seams, union_m=total,
                             errors={group: dict(original_m=total-v['reference_m'],
                                                 matched_raster_m=total-v['facets_m']-v['seams_m'])
                                     for group,v in ref.items() if group != 'circle'}))
        rows.append(dict(cells_per_diameter=n, measurements=data))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('controls', type=Path)
    p.add_argument('histories', nargs='+', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    result = measure(json.loads(args.controls.read_bytes()), [json.loads(h.read_bytes()) for h in args.histories])
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
