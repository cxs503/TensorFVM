"""Quantify the pressure-space refinement error at fixed Hysing transport resolution."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure
from scripts.compare_hysing_volume_fit import check_cli
from scripts.verify_hysing_polygon_consensus import reference_regions


def study(reference, archive, cells=(8, 16), *, compare_interface_work=False):
    model = 'rt0_matched_specific_clock'
    areas = reference_regions(reference, 8)[0]["skirt"]["reference_m2"]
    rows = []
    for n in cells:
        refined = archive/f'{model}_subcells2_history_{n}.json'
        pair = [(model, 1, archive/f'{model}_history_{n}.json'), (model, 2, refined)]
        if compare_interface_work:
            pair = [(model, 2, refined), ("rt0_matched_specific_jump", 2,
                     archive/f'rt0_matched_specific_jump_subcells2_history_{n}.json')]
        for formulation, r, path in pair:
            h = json.loads(path.read_bytes())
            if (h['model'], h['cpd'], h['case'], h.get('pressure_refinement', 1), h['relative_material_momentum']) != (formulation, n, 2, r, True):
                raise ValueError('expected Case 2 transport-matched pressure with the specified subcell grid')
            score, = measure(reference, [path])
            rows.append(dict(cells=n, refinement=r, accepted_steps=len(h['time_s'])-1,
                             speed_rms_mm_s=score['speed_mm_s']['solver_to_mean_rms'],
                             mean_skirt_error_cm2=score['skirt_cm2']['mean_difference'],
                             group_coverage={g:s['skirt']['common_m2']/areas[g]
                                             for g,s in h['terminal_shape'].items()},
                             group_skirt_error_cm2={g:1e4*s['skirt']['symmetric_difference_m2']
                                                    for g,s in h['terminal_shape'].items()}))
            if compare_interface_work:
                rows[-1]['model'] = formulation
                # Inclusion-exclusion recovers the simulated skirt area
                # independently with each group's reference polygon.
                volumes = [s['skirt']['union_m2'] + s['skirt']['common_m2'] - areas[g]
                           for g,s in h['terminal_shape'].items()]
                if max(volumes) - min(volumes) > 1e-12 or min(volumes) < -1e-12:
                    raise ArithmeticError("terminal polygons disagree on the simulated skirt area")
                rows[-1]['solver_skirt_area_cm2'] = 1e4 * max(0., sum(volumes)/len(volumes))
    report_prefix = 'rt0_implicit_subcells'
    if compare_interface_work:
        model = 'rt0_matched_specific_jump'
        report_prefix = 'rt0_specific_jump'
    history = json.loads((archive/f'{model}_subcells2_history_8.json').read_bytes())
    reports = [json.loads((archive/f'{report_prefix}_cli_{d}.json').read_bytes()) for d in (1,999)]
    digest=hashlib.sha256((archive/'hysing_trajectory_reference.json').read_bytes()).hexdigest()
    for d, report in zip((1,999),reports):
        if (report['case'], report['cells_per_diameter'], report['formulation'], report['canonical_material_units'],
                report['pressure_refinement'], report['unit_scales']['density_kg_m3'], report['reference_sha256']) != (2,8,model,True,2,d,digest):
            raise ValueError('wheel formulation or physical reference differs')
    if any(reports[0][k] != reports[1][k] for k in ('samples','accepted_steps','solver_time_s')):
        raise ArithmeticError('density units changed the accepted samples')
    return dict(trajectories=rows, wheel_samples=[check_cli(report,history,transport_reconstruction='youngs') for report in reports])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--cells', nargs='+', type=int, default=[8,16], help='transport resolutions with paired archived trajectories')
    parser.add_argument('--compare-interface-work', action='store_true',
                        help='hold the 2x2 pressure grid fixed and vary capillary work')
    parser.add_argument('--check-against',type=Path)
    args=parser.parse_args()
    result=study(args.reference,args.archive,args.cells,compare_interface_work=args.compare_interface_work)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
