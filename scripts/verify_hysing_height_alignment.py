"""Measure how much terminal contour error remains at the same vertical centroid."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

if __package__:
    from .verify_hysing_featflow import records
    from .verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_reference_grid import cell_fractions, polygon_cell_moments
else:
    from verify_hysing_featflow import records
    from verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_reference_grid import cell_fractions, polygon_cell_moments


def horizontal_slice_budget(gas, reference, cell_area):
    """Split cell-area L1 into per-row volume mismatch and lateral placement.

    Within each horizontal row the excess and missing gas can coexist.
    The absolute net excess is unavoidable when moving gas only horizontally.
    Twice the smaller of excess and deficit gives the remaining L1.
    """
    delta = gas - reference
    excess = delta.clamp_min(0).sum(dim=1)
    missing = (-delta).clamp_min(0).sum(dim=1)
    return {"row_area_mismatch_m2": float((excess - missing).abs().sum()) * cell_area,
            "lateral_placement_m2": float(torch.minimum(excess, missing).sum()) * (2 * cell_area)}


def aligned_error(gas, moments, h, traces, reference, reference_height):
    ny, nx = gas.shape
    centre = bubble_metrics(1. - gas, h, h, centered_gas_moments=moments,
                            compute_circularity=False)["yc"]
    shift = centre - reference_height
    moved = [np.asarray(line) + [0., shift] for line in traces]
    if any(np.min(line[:, 1]) < 0 or np.max(line[:, 1]) > ny*h for line in moved):
        raise ValueError("height alignment would move the reference polygon outside the tank")
    aligned = cell_fractions(moved, nx, ny, h, h)
    area = float(reference.sum()) * h*h
    if not np.isclose(float(aligned.sum()) * h*h, area, atol=1.e-12, rtol=1.e-12):
        raise ValueError("height alignment changed the reference gas area")
    return dict(raw_slice_budget=horizontal_slice_budget(gas, reference, h*h),
                aligned_slice_budget=horizontal_slice_budget(gas, aligned, h*h),
                vertical_shift_m=shift, reference_centroid_y_m=reference_height,
                numerical_centroid_y_m=centre, reference_area_m2=area,
                raw_l1_m2=float((gas-reference).abs().sum())*h*h,
                aligned_l1_m2=float((gas-aligned).abs().sum())*h*h)


def compare(directory, run, checkpoint):
    n = run["cpd"]
    h = .5/n
    if run["end_s"] != 3. or checkpoint["steps"] != run["steps"]:
        raise ValueError("expected a completed 3 s run and its final checkpoint")
    if json.loads(checkpoint["history"])[-1] != run["paired_history"][-1]:
        raise ValueError("checkpoint terminal observations differ from the run")
    original = list(records(directory, 2))
    if {g:digests for g, _, _, digests in original} != run["files_sha256"]:
        raise ValueError("reference digests differ from the coupled run")
    methods = {}
    for group, _, traces, _ in original:
        source, source_moments = polygon_cell_moments(traces, 2*n, 4*n, h, h)
        height = bubble_metrics(1. - source, h, h, centered_gas_moments=source_moments,
                                compute_circularity=False)["yc"]
        for name, state in checkpoint["states"].items():
            if name == "baseline":
                continue
            alpha = state["alpha"]
            if state["time"] != run["end_s"] or alpha.shape != source.shape:
                raise ValueError("checkpoint time or grid differs from the coupled run")
            moment = state.get("moments")
            if name == "plic_donor" or moment is None:
                moment = plic_moments(alpha)
            row = aligned_error(1.-alpha, moment, h, traces, source, height)
            expected = run["methods"][name]["errors"][group]["area_l1_m2"]
            if not np.isclose(row["raw_l1_m2"], expected, atol=1.e-13, rtol=1.e-12):
                raise ValueError("checkpoint contour error differs from the archived run")
            common = common_with_reference(alpha, h, h, traces)
            geometry = overlap_metrics(1. - alpha, source, common, h, h)
            resolved = geometry["full"]["symmetric_difference_m2"] - 2 * geometry["full"]["unshared_within_cell_m2"]
            if not np.isclose(resolved, expected, atol=1.e-13, rtol=1.e-12):
                raise ValueError("subcell intersection is inconsistent with the grid-area difference")
            row["youngs_geometric_overlap"] = geometry
            methods.setdefault(name, {})[group] = row
    return dict(cpd=n, steps=run["steps"], start_s=run["start_s"], end_s=run["end_s"], methods=methods,
                source=run["source"], files_sha256=run["files_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    print(json.dumps(compare(args.directory, json.loads(args.run.read_text()), state), indent=2, allow_nan=False))
