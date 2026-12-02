"""Measure subcell donor shape and first-moment reconstruction on the three native Case 2 contours."""
import argparse
import json
from pathlib import Path

import torch
from tensorfvm.vof_plic import parabolic_height_moments

if __package__:
    from .verify_hysing_featflow import SOURCE, records
    from .verify_hysing_geometric_overlap import common_with_reference
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_featflow import SOURCE, records
    from verify_hysing_geometric_overlap import common_with_reference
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
            area_errors = {}
            for method in ("youngs", "elvira", "lvira"):
                common = common_with_reference(1.0 - gas, h, h, contours, method)
                # PLIC and polygon have equal area cell by cell. Each omitted
                # polygon area therefore contributes twice to the symmetric difference.
                area_errors[method] = float((gas - common).sum()) * (2.0 * h**2)
                difference = plic_moments(1.0 - gas, method=method) - reference
                errors[method] = float(torch.linalg.vector_norm(difference, dim=-1).sum()) * h**3
            fitted, valid = parabolic_height_moments(gas)
            combined = torch.where(valid[..., None], fitted, plic_moments(1.0 - gas))
            errors["height_quadratic"] = float(torch.linalg.vector_norm(combined - reference, dim=-1).sum()) * h**3
            clipped, clipped_valid = parabolic_height_moments(gas, clip_faces=True)
            combined = torch.where(clipped_valid[..., None], clipped, plic_moments(1.0 - gas))
            errors["height_clipped"] = float(torch.linalg.vector_norm(combined - reference, dim=-1).sum()) * h**3
            grids[n] = {"cell_width_m": h, "gas_area_m2": float(gas.sum()) * h**2,
                        "quadratic_graph_cells": int(valid.sum()), "clipped_graph_cells": int(clipped_valid.sum()),
                        "summed_cell_moment_error_m3": errors,
                        "symmetric_difference_m2": area_errors}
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
