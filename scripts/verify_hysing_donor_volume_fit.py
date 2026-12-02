"""Measure donor first-moment reconstruction on the three native Case 2 contours."""
import argparse
import json
from pathlib import Path

import torch

if __package__:
    from .verify_hysing_featflow import SOURCE, records
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import SOURCE, records
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_reference_grid import polygon_cell_moments


def run(directory, resolutions):
    result = {"source": SOURCE, "case": 2, "time_s": 3.0, "groups": {}}
    for group, _, contours, hashes in records(directory, 2):
        grids = {}
        for n in resolutions:
            h = 0.5 / n
            gas, reference = polygon_cell_moments(contours, 2*n, 4*n, h, h)
            errors = {}
            for method in ("youngs", "elvira", "lvira"):
                difference = plic_moments(1.0 - gas, method=method) - reference
                errors[method] = float(torch.linalg.vector_norm(difference, dim=-1).sum()) * h**3
            grids[n] = {"cell_width_m": h, "gas_area_m2": float(gas.sum()) * h**2,
                        "summed_cell_moment_error_m3": errors}
        result["groups"][group] = {"files_sha256": hashes, "grids": grids}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, nargs="+", default=[8, 16, 32, 64])
    args = parser.parse_args()
    if min(args.cpd) < 1:
        parser.error("resolutions must be positive")
    print(json.dumps(run(args.directory, args.cpd), indent=2, allow_nan=False))
