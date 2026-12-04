"""Attribute the 24-to-32-cell terminal gas-area change to directional face transfers."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare


def integrate(history):
    windows = history['windows']
    if windows[0]['start_s'] != 0. or windows[-1]['end_s'] != 3.:
        raise ValueError('full three-second history required')
    for a,b in zip(windows,windows[1:]):
        if a['end_s'] != b['start_s']:
            raise ValueError('gap in accepted time intervals')
        np.testing.assert_allclose(a['final_m2'],b['initial_m2'],rtol=0.,atol=1e-13)
    def summed(key):
        return np.sum([w[key] for w in windows],axis=0)*1e4
    up,down = summed('upward_m2'),summed('downward_m2')
    if np.any(up<0.) or np.any(down<0.):
        raise ValueError('directional transfer magnitudes must be nonnegative')
    parts=dict(initial_cm2=1e4*np.asarray(windows[0]['initial_m2']),
               lower_up_cm2=up[:-1],lower_down_cm2=-down[:-1],
               upper_up_cm2=-up[1:],upper_down_cm2=down[1:],
               compression_cm2=summed('compression_m2'),bounds_cm2=summed('bounds_change_m2'))
    final=1e4*np.asarray(windows[-1]['final_m2'])
    np.testing.assert_allclose(sum(parts.values()),final,rtol=0.,atol=1e-8)
    return parts,final


def measure(directory):
    def read(name):
        return json.loads((directory/name).read_bytes())
    reference=read('case2_skirt_band_envelope_three_grids.json')
    heights=reference['height_edges_m']
    results=[]
    for method in ('youngs','elvira'):
        by_grid=[]
        for n in (24,32):
            history=read(f'case2_resolved_{method}_band_flux_{n}.json')
            if history['heights_m'] != heights or history['cells_per_diameter'] != n:
                raise ValueError('inconsistent grid or physical band boundaries')
            parts,final=integrate(history)
            source,=[r for r in reference['runs'] if r['cells']==n and r['transport']==method]
            np.testing.assert_allclose(final,source['gas_cm2'],atol=1e-8,rtol=0.)
            by_grid.append((parts,final))
        (coarse,v0),(fine,v1)=by_grid
        delta={k:fine[k]-coarse[k] for k in fine}
        np.testing.assert_allclose(sum(delta.values()),v1-v0,rtol=0.,atol=1e-8)
        for k,(lo,hi) in enumerate(zip(heights,heights[1:])):
            refs={group:vol[k] for group,vol in reference['reference_area_cm2'].items()}
            results.append(dict(transport=method,height_m=[lo,hi],reference_cm2=refs,
                                gas_24_cm2=v0[k],gas_32_cm2=v1[k],change_cm2=v1[k]-v0[k],
                                contributions_cm2={key:arr[k] for key,arr in delta.items()}))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    rows=measure(args.directory)
    if args.check_against:
        compare(rows,json.loads(args.check_against.read_bytes()))
    print(json.dumps(rows,indent=2,allow_nan=False))
