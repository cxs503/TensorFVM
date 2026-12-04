"""Bound satellite footprint overlap using terminal cell inventories and the TP2D contour."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import polygon_gas_loop, records
from scripts.verify_hysing_geometric_overlap import satellite_footprints
from scripts.verify_hysing_reference_grid import cell_fractions


def measure(reference, archive, fixed_windows):
    windows = json.loads(fixed_windows.read_bytes())
    traces, digests = next((lines, hashes) for name, _, lines, hashes in records(reference, 2)
                           if name == "TP2D")
    if digests != windows["reference_hashes"]:
        raise ValueError("reference differs from the independently measured footprint intersections")
    rows = []
    for n in (32, 48):
        h = .5/n
        gas_fields = {"rasterized_TP2D": cell_fractions(traces, 2*n, 4*n, h, h)}
        for method in ("youngs", "elvira"):
            r = json.loads((archive/f"case2_transport_{method}_history_{n}.json").read_bytes())
            if (r["case"], r["cpd"], r["time_s"][-1], r.get("transport_reconstruction", "youngs")) != (2, n, 3., method):
                raise ValueError("wrong terminal field")
            gas_fields[method] = 1.-torch.tensor(r["terminal_liquid_fraction"], dtype=torch.float64)
        for side, trace in zip(("left", "right"), satellite_footprints(traces), strict=True):
            target = cell_fractions([trace], 2*n, 4*n, h, h)
            cell_cm2 = 1.e4*h*h
            reference_cm2 = polygon_gas_loop(trace)["area_m2"]*1.e4
            if not math.isclose(target.sum().item()*cell_cm2, reference_cm2, abs_tol=2.e-9, rel_tol=0.):
                raise ArithmeticError("cell integrals disagree with polygon area")
            for method, gas in gas_fields.items():
                if gas.shape != target.shape or not torch.all((gas >= 0.) & (gas <= 1.)):
                    raise ValueError("invalid cell inventories")
                lower = (gas + target - 1.).clamp_min(0.).sum().item()*cell_cm2
                upper = torch.minimum(gas, target).sum().item()*cell_cm2
                observed, = (r["gas_in_satellite_cm2"] for r in windows["rows"]
                             if (r["cells"], r["side"], r["field"]) == (n, side, method))
                if not lower-2.e-9 <= observed <= upper+2.e-9:
                    raise ArithmeticError("reconstructed overlap violates cell inventory bounds")
                if method == "rasterized_TP2D" and abs(reference_cm2-upper) > 2.e-9:
                    raise ArithmeticError("reference field cannot recover its own polygon")
                rows.append(dict(cells=n, side=side, field=method, reference_cm2=reference_cm2,
                                 lower_cm2=lower, upper_cm2=upper, measured_cm2=observed,
                                 minimum_missing_cm2=max(0., reference_cm2-upper),
                                 maximum_extra_overlap_cm2=max(0., upper-observed)))
    return dict(reference_hashes=digests, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("fixed_windows", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.archive, args.fixed_windows)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
