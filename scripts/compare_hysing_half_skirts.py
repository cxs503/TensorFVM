"""Separate the area discrepancy and unmatched placement in the Case 2 skirt."""
import argparse
import json
import math
from pathlib import Path


def compare(half_histories, full_study):
    rows = []
    for history in half_histories:
        n = history['cpd']
        if not (history['case'] == 2 and history.get('mirrored_half')
                and history['pressure_link_width'] is None and history['time_s'][-1] == 3.):
            raise ValueError("expected the three-second Case 2 arithmetic-pressure half tank")
        base, = (r for r in full_study if r['cpd'] == n and r['width'] is None)
        simulated_areas = []
        for group, shape in history['terminal_shape'].items():
            skirt = shape['skirt']
            reference = base['shape'][group]['skirt']['reference_m2']
            common = skirt['common_m2']
            simulated = skirt['union_m2'] + common - reference
            simulated_areas.append(simulated)
            area_difference = abs(simulated - reference)
            placement_difference = 2 * (min(simulated, reference) - common)
            if placement_difference < -1e-12 or not math.isclose(
                    area_difference + placement_difference, skirt['symmetric_difference_m2'],
                    abs_tol=1e-12, rel_tol=1e-10):
                raise ValueError("skirt difference disagrees with the polygon areas")
            rows.append(dict(cpd=n, group=group, steps=len(history['time_s'])-1,
                             speed_rms_mm_s=1000*history['errors'][group]['rise_velocity_m_s']['rms'],
                             full_tank_speed_rms_mm_s=1000*base['errors'][group]['rise_velocity_m_s']['rms'],
                             whole_jaccard=shape['full']['geometric_jaccard'],
                             skirt_jaccard=skirt['geometric_jaccard'], simulated_skirt_m2=simulated,
                             reference_skirt_m2=reference, common_skirt_m2=common,
                             area_difference_m2=area_difference,
                             placement_difference_m2=max(0., placement_difference)))
        if max(simulated_areas) - min(simulated_areas) > 1e-12:
            raise ValueError("simulated skirt area changed with reference group")
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('histories', type=Path)
    p.add_argument('full_study', type=Path)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    rows = compare(json.loads(args.histories.read_text()), json.loads(args.full_study.read_text()))
    if args.check_against:
        from check_hysing_centroid_feedback import compare as check
        check(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
