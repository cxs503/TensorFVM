"""Measure Case 1 velocity and centre errors plus full-outline area errors in SI."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_trajectory_spread import measure as trajectory_errors


def measure(reference, archive, *, compare_vertices=False):
    histories = []
    for n in (8, 16):
        variants = ('graph_vertices', 'cubic_graph_vertices') if compare_vertices else ('rt0_specific_clock', 'rt0_matched_specific_clock')
        for variant in variants:
            model = 'rt0_matched_specific_jump' if compare_vertices else variant
            h = json.loads((archive/f'case1_{variant}_history_{n}.json').read_bytes())
            if (h['case'], h['cpd'], h['model'], h['time_s'][-1], h['relative_material_momentum']) != (1, n, model, 3., True):
                raise ValueError('expected a complete Case 1 relative-momentum trajectory')
            if compare_vertices and (not h.get(variant) or h.get("pressure_refinement") != 2
                                     or not h.get("fourth_order_jump") or
                                     (variant == "graph_vertices" and h.get("cubic_graph_vertices"))):
                raise ValueError("inconsistent vertex interpolation controls")
            histories.append(h)
    rows = []
    for h, r in zip(histories, trajectory_errors(reference, histories)['runs']):
        fields = r['fields']
        shape = {g: 1e4*v['full']['symmetric_difference_m2'] for g,v in h['terminal_shape'].items()}
        rows.append(dict(model=h['model'], cells=h['cpd'], steps=len(h['time_s'])-1,
                         speed_rms_mm_s=1000*fields['rise_velocity_m_s']['solver_to_mean_rms'],
                         speed_reference_spread_mm_s=1000*fields['rise_velocity_m_s']['reference_rms_floor'],
                         height_rms_mm=1000*fields['centroid_y_m']['solver_to_mean_rms'],
                         full_shape_cm2=shape))
        if compare_vertices:
            rows[-1]['vertex_rule'] = 'cubic_graph_vertices' if h.get('cubic_graph_vertices') else 'graph_vertices'
    return rows


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--compare-vertices', action='store_true')
    parser.add_argument('--check-against',type=Path)
    args=parser.parse_args()
    result=measure(args.reference,args.archive,compare_vertices=args.compare_vertices)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
