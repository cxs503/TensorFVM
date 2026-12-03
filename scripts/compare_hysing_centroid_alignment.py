"""Measure terminal contour mismatch after removing the observed vertical centroid offset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .hysing_restart import read_checkpoint
    from .verify_hysing_featflow import SOURCE, records
    from .verify_hysing_reference_grid import cell_fractions
else:
    from hysing_restart import read_checkpoint
    from verify_hysing_featflow import SOURCE, records
    from verify_hysing_reference_grid import cell_fractions


def centroid_height(gas, dx):
    heights = (torch.arange(gas.shape[0], dtype=gas.dtype) + .5) * dx
    return float(heights @ gas.sum(dim=1) / gas.sum())


def vertical_alignment(gas, contours, reference, dx):
    """Translate the reference polygons once by the measured cell-centre displacement."""
    ny, nx = gas.shape
    shift = centroid_height(gas, dx) - centroid_height(reference, dx)
    moved = [np.asarray(line) + [0., shift] for line in contours]
    if any(line[:, 1].min() < 0. or line[:, 1].max() > ny*dx for line in moved):
        raise ValueError("translated reference extends beyond the tank")
    aligned = cell_fractions(moved, nx, ny, dx, dx)
    return dict(shift_m=shift, raw_l1_m2=float((gas-reference).abs().sum())*dx**2,
                aligned_l1_m2=float((gas-aligned).abs().sum())*dx**2,
                residual_centroid_offset_m=centroid_height(gas, dx)-centroid_height(aligned, dx),
                reference_area_change_m2=float((aligned-reference).sum())*dx**2)


def evaluate(directory, report, checkpoint):
    state = read_checkpoint(checkpoint)
    if state is None or state["steps"] != report["steps"] or json.loads(state["history"]) != report["paired_history"]:
        raise ValueError("checkpoint must reproduce this report's accepted history")
    n = report["cpd"]
    dx = .5/n
    groups = {}
    for group, _, contours, hashes in records(directory, 2):
        if hashes != report["files_sha256"][group] or report["source"] != SOURCE:
            raise ValueError("reference files differ from the original run")
        reference = cell_fractions(contours, 2*n, 4*n, dx, dx)
        groups[group] = {}
        for name in ("plic_donor", "moments", "reconstructed_moments"):
            field = state["states"][name]
            if field["time"] != 3. or field["alpha"].shape != reference.shape:
                raise ValueError("terminal fields must match the 3 s observation grid")
            row = vertical_alignment(1.-field["alpha"], contours, reference, dx)
            original = report["methods"][name]["errors"][group]["area_l1_m2"]
            if abs(row["raw_l1_m2"] - original) > 1e-13 or abs(row["reference_area_change_m2"]) > 1e-13:
                raise ValueError("raw overlap or translated reference area failed to close")
            groups[group][name] = row
    return dict(cells_per_diameter=n, time_s=3., source=SOURCE, files_sha256=report["files_sha256"], groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "report", "checkpoint"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, json.loads(args.report.read_text()), args.checkpoint),
                     indent=2, allow_nan=False))
