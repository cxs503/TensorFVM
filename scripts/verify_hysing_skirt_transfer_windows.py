"""Trace gas transport across 13 physical height bands on the accepted Hysing clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_moving_pressure import trial_solver
from scripts.verify_hysing_polygon_consensus import reference_regions
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def band_sum(cells, stride):
    return cells[:13*stride].reshape(13, stride, -1).sum(dim=(1, 2)).numpy()


def transport(ledger, stride, cell_area):
    faces = ledger["gas_flux_y"][:13*stride+1:stride]
    # Split by direction before summing across the tank, retaining counterflow.
    up = faces.clamp_min(0.).sum(dim=1).numpy()
    down = (-faces).clamp_min(0.).sum(dim=1).numpy()
    compression = band_sum(ledger["gas_compression"], stride)
    bounds = band_sum(ledger["gas_bounds_change"], stride)
    return tuple(cell_area*x for x in (up, down, compression, bounds))


def measure(directory, history):
    model, n = history["model"], history["cpd"]
    graph_model = model == "rt0_matched_specific_jump"
    if (model not in ("rt0_capillary", "rt0_matched_capillary", "rt0_matched_specific_jump") or n < 8 or n % 8
            or history["case"] != 2 or history.get("mirrored_half")):
        raise ValueError("expected an aligned full-tank Case 2 capillary trajectory")
    factory = trial_solver(model)
    if graph_model:
        from tensorfvm.twophase_gap.hysing_rt0 import with_jump_curvature, with_pressure_refinement
        if (history.get("pressure_refinement") != 2 or not history.get("fourth_order_jump")
                or not history.get("relative_material_momentum")):
            raise ValueError("expected the five-column relative-momentum trajectory at 2x2 pressure refinement")
        factory = with_pressure_refinement(factory, model, 2)
        factory = with_jump_curvature(factory, model, True, history.get("smooth_jump",False),
                                     history.get("graph_vertices",False))
    s = make_hysing_solver(2, n, "plic", solver_type=factory, exact_disc=True,
                           relative_material_momentum=history.get("relative_material_momentum",False),
                           material_momentum=True, conservative_stress=True, harmonic_vertex=True,
                           curvature="height_parabola")
    stride, area = n//8, s.dx*s.dy
    times = history["time_s"]
    if times[0] != 0. or times[-1] != 3.:
        raise ValueError("need an accepted clock from 0 to 3 s")
    start = 0
    initial = area*band_sum(1.-s.alpha, stride)
    windows = []
    up, down = np.zeros(14), np.zeros(14)
    compression, bounds = np.zeros(13), np.zeros(13)
    for step, t in enumerate(times[1:], start=1):
        s.step(min(s.stable_time_step(), 3.-s.time))
        if s.time != t:
            raise ArithmeticError(f"accepted clock differs at step {step}")
        u, d, c, b = transport(s.plic_flux_ledger, stride, area)
        up += u
        down += d
        compression += c
        bounds += b
        if s.time < (len(windows)+1)*.25:
            continue
        final = area*band_sum(1.-s.alpha, stride)
        residual = final-initial + np.diff(up-down) - compression-bounds
        if np.max(np.abs(residual)) > 1.e-12:
            raise ArithmeticError("physical strip inventory does not close")
        windows.append(dict(start_s=times[start], end_s=t, steps=step-start,
                            initial_m2=initial.tolist(), final_m2=final.tolist(),
                            upward_m2=up.tolist(), downward_m2=down.tolist(),
                            compression_m2=compression.tolist(), bounds_change_m2=bounds.tolist(),
                            residual_m2=residual.tolist()))
        start, initial = step, final
        for v in (up, down, compression, bounds):
            v.fill(0.)
    if len(windows) != 12 or start != len(times)-1:
        raise ArithmeticError("expected twelve accepted quarter-second windows")
    ref, hashes = reference_regions(directory, 8)
    if hashes != history["files_sha256"]:
        raise ValueError("external reference files differ from the archived trajectory")
    for group, target in ref["skirt"]["reference_m2"].items():
        shape = history["terminal_shape"][group]["skirt"]
        expected = shape["union_m2"] + shape["common_m2"] - target
        if abs(float(initial.sum())-expected) > 1.e-12:
            raise ArithmeticError("final inventory differs from the archived polygon comparison")
    return dict(model=model, **({"graph_vertices":history.get("graph_vertices",False)} if graph_model else {}), cells_per_diameter=n, heights_m=[i/16 for i in range(14)],
                reference_files_sha256=hashes, reference_skirt_m2=ref["skirt"]["reference_m2"], windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.references, json.loads(args.history.read_text()))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
