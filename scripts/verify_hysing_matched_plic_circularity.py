"""Apply the same PLIC perimeter observation to independent outlines and coupled terminal fields."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.vof_plic import gas_interface_perimeter, reconstruct


def threshold_observation(alpha, h, threshold):
    # Only the observation changes. Include the signed area change and its
    # absolute counterpart to reveal cancellation when tiny phases are removed.
    clean = torch.where(alpha <= threshold, 0., torch.where(alpha >= 1.-threshold, 1., alpha))
    delta = alpha-clean
    plane = reconstruct(clean, method='elvira', plane_tolerance=0.)
    facets, seams = map(float, gas_interface_perimeter(clean, *plane, h, h))
    area = (1.-clean).sum().item()*h*h
    return dict(circularity=2*math.sqrt(math.pi*area)/(facets+seams), facets_m=facets, seams_m=seams,
                cells_changed=(clean!=alpha).sum().item(), signed_area_change_cm2=delta.sum().item()*h*h*1e4,
                absolute_area_change_cm2=delta.abs().sum().item()*h*h*1e4)


def measure(reference, directory, paths):
    thresholds = (0.,1.e-14,1.e-12,1.e-8,1.e-4)
    controls = {}
    for group, _, traces, _ in records(directory,2):
        for n in (24,32):
            h=.5/n
            raw=1.-cell_fractions(traces, 2*n, 4*n, h, h)
            controls[n,group]=[threshold_observation(raw,h,epsilon) for epsilon in thresholds]
    rows = []
    for path in paths:
        history = json.loads(path.read_bytes())
        n = history['cpd']
        if (history['case'], history['model'], history['curvature'], history['time_s'][-1]) != (
                2, 'rt0_capillary', 'height_circular_resolved_extension', 3.):
            raise ValueError('expected a complete Case 2 resolved-donor trajectory')
        h = .5/n
        alpha = torch.tensor(history['terminal_liquid_fraction'], dtype=torch.float64)
        if alpha.shape != (4*n, 2*n):
            raise ValueError('expected a full tank')
        area = (1-alpha).sum().item()*h*h
        num = 2*math.sqrt(math.pi*area)
        observers = {}
        for observer in ('youngs', 'elvira', 'lvira'):
            normal, cut = reconstruct(alpha, method=observer, plane_tolerance=0.)
            facets, seams = map(float,gas_interface_perimeter(alpha,normal,cut,h,h))
            c = {'facet':num/facets, 'union':num/(facets+seams)}
            groups = {}
            for r in reference['rows']:
                if r['cells_per_diameter'] != n:
                    continue
                g = r['group']
                if history['files_sha256'][g] != r['source_hashes']:
                    raise ValueError('reference and trajectory source hashes differ')
                o = r['observers'][observer]
                parts = {}
                for kind in c:
                    reference_bias = o[kind+'_circularity_bias']
                    matched = c[kind] - (r['polygon_circularity']+reference_bias)
                    total = c[kind] - r['published']
                    tabulation = r['polygon_circularity'] - r['published']
                    if not math.isclose(total,matched+reference_bias+tabulation,abs_tol=1e-13,rel_tol=0.):
                        raise ArithmeticError('circularity components fail closure')
                    parts[kind] = dict(matched_difference=matched,reference_bias=reference_bias,
                                       polygon_minus_table=tabulation,terminal_minus_table=total)
                groups[g] = parts
            if set(groups) != {'TP2D','FreeLIFE','MooNMD'}:
                raise ValueError('expected all three independent outlines')
            observers[observer] = dict(facets_m=facets,seams_m=seams,circularity=c,groups=groups)
        sweep = []
        for i,epsilon in enumerate(thresholds):
            obs = threshold_observation(alpha,h,epsilon)
            delta = {group: obs['circularity']-controls[n,group][i]['circularity']
                     for group in ('TP2D','FreeLIFE','MooNMD')}
            sweep.append(dict(threshold=epsilon, observation=obs, matched_to_raw_polygons=delta,
                              reference_observations={g:controls[n,g][i] for g in delta}))
        rows.append(dict(threshold_sweep=sweep, cells=n,transport=history.get('transport_reconstruction','youngs'),
                         gas_area_m2=area,observers=observers))
    if len(rows)!=6 or {(r['cells'],r['transport']) for r in rows}!={(n,m) for n in (24,32) for m in ('youngs','elvira','lvira')}:
        raise ValueError('expected six distinct histories')
    return rows


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('reference_directory',type=Path)
    p.add_argument('histories',type=Path,nargs='+')
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=measure(json.loads(args.reference.read_bytes()),args.reference_directory,args.histories)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
