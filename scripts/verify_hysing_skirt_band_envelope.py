"""Measure terminal strip inventories against the three independent Case 2 outlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.extract_hysing_shape_reference import area_below_cut
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_skirt_placement import measure as measure_overlap


def measure(reference, assets, cells=(16,32)):
    bands = np.arange(14)/16
    references = {}
    hashes = {}
    for group, _, traces, digest in records(reference, 2):
        # Independent of the cell-by-cell PLIC overlap: clip the original loops.
        cumulative = [sum(area_below_cut(loop, y) for loop in traces) for y in bands]
        references[group] = np.diff(cumulative)*1e4
        hashes[group] = digest
    low = np.min(list(references.values()), axis=0)
    high = np.max(list(references.values()), axis=0)
    result = []
    for n in cells:
        h = .5/n
        for method in ('youngs', 'elvira'):
            if n == 16:
                file = f'case2_resolved_{method}_skirt_field_16.json'
            elif n == 24:
                file = ('case2_curvature_resolved_history_24.json' if method == 'youngs'
                        else 'case2_resolved_elvira_history_24.json')
            else:
                file = f'case2_transport_{method}_history_{n}.json'
            field = json.loads((assets/file).read_bytes())
            alpha = field['liquid_fraction'] if n == 16 else field['terminal_liquid_fraction']
            gas = 1-np.asarray(alpha)
            if gas.shape != (4*n, 2*n) or not np.all((gas >= 0) & (gas <= 1)):
                raise ValueError("invalid terminal liquid fractions")
            stride = round(1/(16*h))
            actual = gas[:13*stride].reshape(13,stride,-1).sum(axis=(1,2))*h*h*1e4
            profile_path = assets/f'case2_resolved_{method}_skirt_placement_{n}.json'
            overlap = (json.loads(profile_path.read_bytes()) if profile_path.is_file()
                       else measure_overlap(reference, field, height_profile=True))
            for group, obs in overlap['groups'].items():
                if obs['reference_hashes'] != hashes[group]:
                    raise ValueError("reference outline hashes differ")
                profile = obs['raw']['height_profile']
                for key, target in [('excess_m2',actual), ('missing_m2',references[group])]:
                    recovered = [(v['common_m2']+v[key])*1e4 for v in profile]
                    np.testing.assert_allclose(recovered, target, rtol=0., atol=1e-8)
            signed = actual-np.clip(actual,low,high)
            result.append(dict(cells=n, transport=method, source=file,
                               gas_cm2=actual.tolist(), signed_outside_cm2=signed.tolist(),
                               total_deficit_cm2=float(np.maximum(-signed,0).sum()),
                               total_excess_cm2=float(np.maximum(signed,0).sum())))
    return dict(height_edges_m=bands.tolist(), reference_area_cm2={k:v.tolist() for k,v in references.items()},
                reference_hashes=hashes,runs=result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('assets',type=Path)
    p.add_argument('--check-against',type=Path)
    p.add_argument('--cells', nargs='+', type=int, choices=(16,24,32,48), default=[16,32])
    args=p.parse_args()
    if len(set(args.cells)) != len(args.cells):
        p.error("grid resolutions must be distinct")
    data=measure(args.reference,args.assets,args.cells)
    if args.check_against:
        compare(data,json.loads(args.check_against.read_bytes()))
    print(json.dumps(data,indent=2,allow_nan=False))
