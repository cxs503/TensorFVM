"""Reconstruct enclosed gas on the original 3 s Hysing reference polygons."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import interface_geometry


def measure(root):
    rows = []
    for case in (1, 2):
        for name, table, outlines, hashes in records(root, case):
            area = perimeter = 0.
            for line in map(np.asarray, outlines):
                # Translate before taking cross products; the archived
                # disconnected bubble components are gas, with no liquid holes.
                x, y = (line-line[0]).T
                area += .5*abs(x @ np.roll(y,-1) - y @ np.roll(x,-1))
                perimeter += np.linalg.norm(np.roll(line,-1,axis=0)-line,axis=1).sum()
            original = 2*math.sqrt(math.pi*area)/perimeter
            for n in (8, 16, 32, 48):
                h = .5/n
                gas = cell_fractions(outlines, 2*n, 4*n, h, h)
                geom = interface_geometry(1.-gas, h, h, enclosed_shape=True)
                enclosed = geom["enclosed_circularity"]
                if enclosed is None or enclosed > 1.+1e-12:
                    raise ValueError("expected closed, bounded gas contours")
                if not math.isclose(geom["gas_area_m2"], area, rel_tol=0, abs_tol=1e-12):
                    raise ValueError("reference polygon area not preserved on the grid")
                rows.append(dict(case=case, group=name, cpd=n, files_sha256=hashes,
                                 published_circularity=float(np.interp(3., table[:,0], table[:,2])),
                                 polygon_circularity=original, polygon_area_m2=area, polygon_perimeter_m=perimeter,
                                 grid_area_m2=geom["enclosed_area_m2"], grid_perimeter_m=geom["contour_length_m"],
                                 grid_circularity=enclosed, grid_minus_polygon=enclosed-original,
                                 conserved_area_circularity=geom["circularity"], raw_gas_loops=len(geom["gas_loops"]),
                                 reference_gas_loops=len(outlines)))
    return dict(source=SOURCE, time_s=3., rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.reference)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
