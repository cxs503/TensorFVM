"""Compare terminal Hysing circularity on the volume-fraction and enclosed-area bases."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, interface_geometry


def perimeter_stages(alpha, spacing):
    """Trace the observation before and after smoothing and transfer to corner nodes."""
    # Work with gas to preserve the production sign convention at exact ties.
    gas = (1 - alpha)[None, None]
    padded = F.pad(gas, (1, 1, 1, 1), mode="replicate")
    cross = gas.new_tensor([[0., .25, 0.], [.25, 0., .25], [0., .25, 0.]])
    smoothed = F.conv2d(padded, cross[None, None])
    corners = F.avg_pool2d(F.pad(smoothed, (1, 1, 1, 1), mode="replicate"), 2, stride=1)
    stages = {}
    for name, values in (("smoothed_centres", smoothed), ("smoothed_nodes", corners)):
        # Only translation-invariant measures are needed on the shifted node grid.
        geom = interface_geometry(1 - values[0, 0], spacing, spacing, enclosed_shape=True)
        if geom["enclosed_circularity"] is None:
            raise ValueError("expected a closed gas contour at each measurement stage")
        stages[name] = dict(perimeter_m=geom["contour_length_m"], area_m2=geom["enclosed_area_m2"],
                            circularity=geom["enclosed_circularity"], gas_loops=len(geom["gas_loops"]))
    return stages


def shape(alpha, spacing, *, trace_stages=False):
    geometry = interface_geometry(alpha, spacing, spacing, enclosed_shape=True)
    enclosed = geometry["enclosed_circularity"]
    if enclosed is None or enclosed > 1.0 + 1e-12:
        raise ValueError("expected closed contours enclosing gas with circularity at most one")
    area = geometry["enclosed_area_m2"]
    volume = geometry["gas_area_m2"]
    mixed = geometry["circularity"]
    if not math.isclose(mixed, enclosed * math.sqrt(volume / area), rel_tol=1e-12):
        raise ArithmeticError("the two area bases must use the same perimeter")
    result = dict(production_circularity=bubble_metrics(alpha, spacing, spacing)["circularity"],
                fraction_area_m2=volume, enclosed_area_m2=area,
                perimeter_m=geometry["contour_length_m"], fraction_circularity=mixed,
                enclosed_circularity=enclosed, gas_loops=len(geometry["gas_loops"]))
    if trace_stages:
        stages = perimeter_stages(alpha, spacing)
        traced = 2*math.sqrt(math.pi*volume) / stages["smoothed_nodes"]["perimeter_m"]
        if not math.isclose(traced, result["production_circularity"], rel_tol=2e-12):
            raise ArithmeticError("independent contour differs from production marching squares")
        result["perimeter_stages"] = stages
    return result


def measure(reference, histories, *, trace_stages=False):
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
        solver = shape(alpha, h, trace_stages=trace_stages)
        if not math.isclose(solver["production_circularity"], history["observations"][-1]["circularity"], abs_tol=1e-12):
            raise ArithmeticError("terminal field disagrees with archived history")
        controls = {}
        for group, table, traces, hashes in refs:
            if history["files_sha256"][group] != hashes or not table[0, 0] <= 3 <= table[-1, 0]:
                raise ValueError("reference version or end time mismatch")
            control = shape(1 - cell_fractions(traces, 2*cells, 4*cells, h, h), h, trace_stages=trace_stages)
            controls[group] = dict(grid=control, published=float(np.interp(3., table[:, 0], table[:, 2])),
                                   enclosed_difference=solver["enclosed_circularity"]-control["enclosed_circularity"])
        rows.append(dict(cells_per_diameter=cells, history=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                         solver=solver, references=controls))
    return dict(time_s=3., reference_source=SOURCE, reference_sha256={g:d for g,_,_,d in refs}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("histories", type=Path, nargs="+")
    parser.add_argument("--trace-perimeter-stages", action="store_true", help="also measure smoothed centre and corner contours")
    args = parser.parse_args()
    print(json.dumps(measure(args.reference, args.histories, trace_stages=args.trace_perimeter_stages), indent=2, allow_nan=False))
