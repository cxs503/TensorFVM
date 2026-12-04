"""Compare full-depth skirt inventories from face ledgers with clipped Case 2 outlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.extract_hysing_shape_reference import area_below_cut
from scripts.verify_hysing_featflow import records


def measure(reference, assets, cells):
    height = np.arange(14)/16
    outlines, hashes = {}, {}
    for group, _, loops, digest in records(reference, 2):
        below = [sum(area_below_cut(loop, y) for loop in loops) for y in height]
        outlines[group] = (1.e4*np.diff(below)).tolist()
        hashes[group] = digest
    lower, upper = np.min(list(outlines.values()), axis=0), np.max(list(outlines.values()), axis=0)
    runs = []
    for method in ("youngs", "elvira", "lvira"):
        ledger = json.loads((assets/f"case2_resolved_{method}_band_flux_{cells}.json").read_bytes())
        if (ledger["heights_m"] != height.tolist() or ledger["reference_files_sha256"] != hashes
                or ledger.get("transport_reconstruction", "youngs") != method or ledger["cells_per_diameter"] != cells):
            raise ValueError("incompatible ledger grid, method or reference outlines")
        windows = ledger["windows"]
        current = np.array(windows[0]["initial_m2"])
        start = 0.
        for step in windows:
            if step["start_s"] != start:
                raise ValueError("non-contiguous flux windows")
            np.testing.assert_allclose(step["initial_m2"], current, atol=1.e-12, rtol=0.)
            net = np.subtract(step["upward_m2"], step["downward_m2"])
            current += -np.diff(net) + np.add(step["compression_m2"], step["bounds_change_m2"])
            np.testing.assert_allclose(current, step["final_m2"], atol=1.e-12, rtol=0.)
            start = step["end_s"]
        if start != 3.:
            raise ValueError("incomplete Case 2 trajectory")
        area = 1.e4*np.array(windows[-1]["final_m2"])
        outside = area-np.clip(area, lower, upper)
        runs.append(dict(method=method, terminal_cm2=area.tolist(), signed_outside_cm2=outside.tolist(),
                         deficit_cm2=float(np.maximum(-outside,0.).sum()), excess_cm2=float(np.maximum(outside,0.).sum()),
                         max_ledger_residual_m2=float(np.abs(current-area*1.e-4).max())))
    return dict(cells_per_diameter=cells, heights_m=height.tolist(), independent_cm2=outlines, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("--cells", type=int, required=True)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.reference, args.assets, args.cells)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
