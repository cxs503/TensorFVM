"""Continuous three-reference area bounds for reconstructed Hysing Case 2 contours."""
import argparse
from itertools import combinations
import json
from pathlib import Path

if __package__:
    from .check_hysing_centroid_feedback import compare
    from .verify_hysing_featflow import records
    from .verify_hysing_reference_grid import cell_fractions, SKIRT_CUT_M
else:
    from check_hysing_centroid_feedback import compare
    from verify_hysing_featflow import records
    from verify_hysing_reference_grid import cell_fractions, SKIRT_CUT_M


def reference_regions(directory, n):
    """Recover area covered by zero, one, two and three original polygons."""
    if n < 8 or n % 8:
        raise ValueError("need a positive integration grid aligned with the skirt cut")
    h = .5 / n
    groups, hashes = {}, {}
    for name, _, traces, files in records(directory, 2):
        groups[name] = traces
        hashes[name] = files
    unions = {}
    for size in (1, 2, 3):
        for names in combinations(groups, size):
            traces = [line for name in names for line in groups[name]]
            gas = cell_fractions(traces, 2*n, 4*n, h, h)
            unions[names] = dict(full=float(gas.sum())*h*h,
                                 skirt=float(gas[:round(SKIRT_CUT_M/h)].sum())*h*h)
    regions = {}
    for region, domain_area in [('full', 2.), ('skirt', SKIRT_CUT_M)]:
        individual = {name: unions[name,][region] for name in groups}
        total = sum(individual.values())
        pair_overlaps = sum(individual[a] + individual[b] - unions[a, b][region]
                            for a, b in combinations(groups, 2))
        union = unions[tuple(groups)][region]
        three = union - total + pair_overlaps
        two = pair_overlaps - 3*three
        one = total - 2*two - 3*three
        areas = [domain_area - union, one, two, three]
        if min(areas) < -1.e-12:
            raise ValueError("invalid overlap partition")
        regions[region] = dict(reference_m2=individual, vote_areas_m2=[max(0., a) for a in areas])
    return regions, hashes


def fixed_area_floor(areas, simulated):
    """Fill the regions having most reference votes first."""
    if simulated < -1.e-12 or simulated > sum(areas) + 1.e-12:
        raise ValueError("simulated gas lies outside the integration domain")
    remaining = max(simulated, 0.)
    votes = 0.
    for k in (3, 2, 1, 0):
        take = min(remaining, areas[k])
        votes += k * take
        remaining -= take
    total = sum(k*a for k, a in enumerate(areas))
    return (total + 3*simulated - 2*votes)/3


def measure(directory, histories, integration_grid=8):
    regions, hashes = reference_regions(directory, integration_grid)
    result = []
    for row in histories:
        if (row['case'] != 2 or row['time_s'][-1] != 3. or row['files_sha256'] != hashes):
            raise ValueError("need a terminal Case 2 trajectory with matching reference hashes")
        summary = {}
        for region, ref in regions.items():
            areas = ref['vote_areas_m2']
            target = ref['reference_m2']
            shapes = {k: row['terminal_shape'][k][region] for k in target}
            simulated = [s['union_m2'] + s['common_m2'] - target[k] for k,s in shapes.items()]
            if max(simulated) - min(simulated) > 1.e-12:
                raise ValueError("inconsistent simulated gas area across polygon comparisons")
            volume = sum(simulated)/3
            mean = sum(s['symmetric_difference_m2'] for s in shapes.values())/3
            free = (areas[1]+areas[2])/3
            fixed = fixed_area_floor(areas, volume)
            if fixed < free-1.e-12 or mean < fixed-1.e-12:
                raise ValueError("measured error below polygon bound")
            summary[region] = dict(simulated_m2=volume, mean_difference_m2=mean,
                                   unconstrained_floor_m2=free, fixed_area_floor_m2=fixed,
                                   extra_due_to_area_m2=fixed-free, excess_at_fixed_area_m2=mean-fixed)
        result.append(dict(cpd=row['cpd'], curvature=row.get('curvature','height_parabola'),
                           pressure_link_width=row['pressure_link_width'],
                           mirrored_half=row.get('mirrored_half',False), regions=summary))
    return dict(reference_files_sha256=hashes, regions=regions, comparisons=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('histories', nargs='+', type=Path)
    p.add_argument('--integration-grid', type=int, default=8)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    histories = []
    for path in args.histories:
        raw = json.loads(path.read_text())
        histories.extend(raw if isinstance(raw, list) else [raw])
    result = measure(args.directory, histories, args.integration_grid)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
