"""Separate terminal shape discrepancy from reference rasterization and tabulation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_contour_minima import minimum
from scripts.compare_hysing_terminal_observer import controls
from scripts.verify_hysing_featflow import records
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics


def measure(root, histories):
    results = []
    reference = {n:controls(root,2,n) for n in (24,32)}
    tables = {name:table for name,table,_,_ in records(root,2)}
    for path in histories:
        row=json.loads(path.read_bytes())
        n=row['cpd']
        if (row['case'],row['curvature'],row['model']) != (2,'height_circular_resolved_extension','rt0_capillary'):
            raise ValueError('expected full-tank Case 2 resolved-donor RT0 histories')
        t=np.asarray(row['time_s'])
        values=np.asarray([x['circularity'] for x in row['observations']])
        if not (t[0]==0 and t[-1]==3 and (np.diff(t)>0).all()):
            raise ValueError('history must cover the original three-second trajectory')
        alpha=torch.tensor(row['terminal_liquid_fraction'],dtype=torch.float64)
        final=bubble_metrics(alpha,.5/n,.5/n)['circularity']
        np.testing.assert_allclose(final,values[-1],atol=1e-12,rtol=1e-12)
        start=row['comparison_start_s']
        times=np.r_[start,t[t>start]]
        low=minimum(times,np.interp(times,t,values))
        groups={}
        for group,r in reference[n].items():
            if r['files_sha256'] != row['files_sha256'][group]:
                raise ValueError('independent reference file hashes differ')
            tab=tables[group]
            knots=np.r_[start,tab[(tab[:,0]>start)&(tab[:,0]<3),0],3.]
            ref_low=minimum(knots,np.interp(knots,tab[:,0],tab[:,2]))
            discrepancy=final-r['published']
            shape=final-r['production']
            raster=r['production']-r['polygon']
            tabulation=r['polygon']-r['published']
            np.testing.assert_allclose(shape+raster+tabulation,discrepancy,atol=1e-14,rtol=0.)
            groups[group]=dict(terminal_minus_published=discrepancy,matched_shape=shape,
                               reference_rasterization=raster,polygon_minus_published=tabulation,
                               reference_minimum=ref_low,minimum_error=low['circularity']-ref_low['circularity'],
                               minimum_time_error_s=low['time_s']-ref_low['time_s'])
        results.append(dict(cells=n,transport=row.get('transport_reconstruction','youngs'),
                            terminal=final,trajectory_minimum=low,groups=groups))
    if {(r['cells'],r['transport']) for r in results} != {(n,m) for n in (24,32) for m in ('youngs','elvira','lvira')} or len(results)!=6:
        raise ValueError('supply the six distinct transport histories')
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('references',type=Path)
    p.add_argument('histories',type=Path,nargs='+')
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=measure(args.references,args.histories)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
