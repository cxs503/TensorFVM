"""Compare terminal Hysing circularity on the volume-fraction and enclosed-area bases."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, interface_geometry


def shape(alpha, spacing):
    geometry = interface_geometry(alpha, spacing, spacing, enclosed_shape=True)
    enclosed = geometry["enclosed_circularity"]
    if enclosed is None or enclosed > 1.0 + 1e-12:
        raise ValueError("expected closed contours enclosing gas with circularity at most one")
    area = geometry["enclosed_area_m2"]
    volume = geometry["gas_area_m2"]
    mixed = geometry["circularity"]
    if not math.isclose(mixed, enclosed * math.sqrt(volume / area), rel_tol=1e-12):
        raise ArithmeticError("the two area bases must use the same perimeter")
    return dict(production_circularity=bubble_metrics(alpha, spacing, spacing)["circularity"],
                fraction_area_m2=volume, enclosed_area_m2=area,
                perimeter_m=geometry["contour_length_m"], fraction_circularity=mixed,
                enclosed_circularity=enclosed, gas_loops=len(geometry["gas_loops"]))


def measure(reference, histories):
    refs = list(records(reference, 2))
    rows = []
    for path in histories:
        raw = path.read_bytes()
        history = json.loads(raw)
        cells = history["cpd"]
        if history["case"] != 2 or not history.get("complementary_split_flux") or history["time_s"][-1] != 3:
            raise ValueError("expected complete complementary-flux Case 2 trajectories")
        h = 0.5 / cells
        alpha = torch.tensor(history["terminal_liquid_fraction"], dtype=torch.float64)
        if alpha.shape != (4*cells, 2*cells):
            raise ValueError("expected the full tank")
        solver = shape(alpha, h)
        if not math.isclose(solver["production_circularity"], history["observations"][-1]["circularity"], abs_tol=1e-12):
            raise ArithmeticError("terminal field disagrees with archived history")
        controls = {}
        for group, table, traces, hashes in refs:
            if history["files_sha256"][group] != hashes or not table[0, 0] <= 3 <= table[-1, 0]:
                raise ValueError("reference version or end time mismatch")
            control = shape(1 - cell_fractions(traces, 2*cells, 4*cells, h, h), h)
            controls[group] = dict(grid=control, published=float(np.interp(3., table[:, 0], table[:, 2])),
                                   enclosed_difference=solver["enclosed_circularity"]-control["enclosed_circularity"])
        rows.append(dict(cells_per_diameter=cells, history=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                         solver=solver, references=controls))
    return dict(time_s=3., reference_source=SOURCE, reference_sha256={g:d for g,_,_,d in refs}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("histories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(measure(args.reference, args.histories), indent=2, allow_nan=False))
