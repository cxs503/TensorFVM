"""Compare alternative discrete perimeters with three independent complete Case 2 outlines."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, contour_area, records
from scripts.verify_hysing_plic_perimeter import crossed_cells
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_plic import reconstruct, gas_interface_perimeter


def terminal_circularity(table, time_s=3.0):
    """Sample the physical comparison time on the published reference clock."""
    if not table[0, 0] <= time_s <= table[-1, 0]:
        raise ValueError("reference history must bracket the comparison time")
    return float(np.interp(time_s, table[:, 0], table[:, 2]))


def measure(root):
    rows = []
    for group, table, traces, hashes in records(root, 2):
        polygons = [np.asarray(line) for line in traces]
        perimeter = sum(np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1).sum() for points in polygons)
        area = sum(contour_area(points) for points in polygons)
        true_circle = 2*math.sqrt(math.pi*area)/perimeter
        for n in (16, 24, 32, 48, 64):
            h = .5/n
            gas = cell_fractions(traces, 2*n, 4*n, h, h)
            mixed = torch.stack([crossed_cells(points,2*n,4*n,h) for points in polygons]).any(dim=0)
            occupied = torch.where(mixed,gas,gas.round())
            change = (occupied-gas).abs().max().item()
            if change > 1e-12 or abs(occupied.sum().item()*h*h - area) > 1e-10:
                raise ArithmeticError("polygon and integrated gas areas disagree")
            alpha = 1.-occupied
            numerator = 2*math.sqrt(math.pi*occupied.sum().item()*h*h)
            observations = {}
            for method in ('youngs','elvira','lvira'):
                normal, cut = reconstruct(alpha,method=method,plane_tolerance=0.)
                facets, seams = map(float,gas_interface_perimeter(alpha,normal,cut,h,h))
                observations[method] = dict(facets_m=facets,seams_m=seams,
                                            facet_circularity_bias=numerator/facets-true_circle,
                                            union_circularity_bias=numerator/(facets+seams)-true_circle)
            rows.append(dict(group=group,cells_per_diameter=n,polygon_count=len(polygons),area_m2=area,
                             perimeter_m=perimeter,polygon_circularity=true_circle,published=terminal_circularity(table),
                             production_circularity_bias=bubble_metrics(alpha,h,h)['circularity']-true_circle,
                             observers=observations,max_bulk_fraction_change=change,source_hashes=hashes))
    return dict(source=SOURCE,reference_time_s=3.0,rows=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('--check-against',type=Path)
    args=p.parse_args()
    result=measure(args.reference)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
