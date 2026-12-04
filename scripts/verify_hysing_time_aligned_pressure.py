"""Compare pressure on every accepted SI clock with a separately integrated unit pair."""
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


def interpolate(left, right, t_left, t_right, time):
    if not t_left <= time <= t_right or t_right <= t_left:
        raise ValueError("converted pressure samples must bracket the physical SI time")
    if time == t_right:
        return right
    return torch.lerp(left, right, (time-t_left)/(t_right-t_left))


def run(cells, reference):
    curvature = reference["face_curvature"]
    scales = (HysingUnitScales(1., 1., 1.), HysingUnitScales(.5, .7, 1000.))
    si, other = [make_hysing_rt0_solver(2, cells, unit_scales=s, formulation="rt0_capillary",
                 canonical_material_units=True, face_curvature=curvature)
                 for s in scales]
    time_unit = scales[1].length_m / scales[1].velocity_m_s
    pressure_unit = scales[1].density_kg_m3 * scales[1].velocity_m_s**2
    end = 3.
    other_end = end/time_unit
    left_time = right_time = 0.
    left = right = other.p * pressure_unit
    si_steps = other_steps = 0
    windows = [dict(start_s=i/4, end_s=(i+1)/4, samples=0) for i in range(12)]
    for_window = ("mean_free_max_Pa", "nearest_to_aligned_max_Pa")
    while si.time < end:
        si.step(min(si.stable_time_step(), end-si.time))
        si_steps += 1
        while right_time < si.time:
            left, left_time = right, right_time
            other.step(min(other.stable_time_step(), other_end-other.time))
            other_steps += 1
            right_time = end if other.time == other_end else other.time*time_unit
            if right_time <= left_time:
                raise ArithmeticError("converted integration clock stalled")
            right = other.p * pressure_unit
        aligned = interpolate(left, right, left_time, right_time, si.time)
        nearest = left if si.time-left_time <= right_time-si.time else right
        error = si.p-aligned
        correction = aligned-nearest
        values = ((error-error.mean()).abs().max().item(),
                  (correction-correction.mean()).abs().max().item())
        # (start,end] includes an accepted step exactly at a quarter boundary.
        window = windows[math.ceil(si.time*4)-1]
        window["samples"] += 1
        for name, value in zip(for_window, values, strict=True):
            if name not in window or value > window[name]:
                window[name] = value
                window[name+"_time_s"] = si.time
    if (si_steps,other_steps) != (reference["si_steps"],reference["converted_steps"]):
        raise ArithmeticError("observing on the SI clock changed the trajectory")
    raw_max = (si.p - right).abs().max().item()
    if abs(raw_max-reference["final_pressure_difference_Pa"]) > 1e-11:
        raise ArithmeticError("terminal pressure differs from independently archived endpoint")
    return dict(cells_per_diameter=cells, si_steps=si_steps, converted_steps=other_steps,
                terminal_raw_max_Pa=raw_max, windows=windows,
                **({"face_curvature": curvature} if curvature != "height_circular_resolved_extension" else {}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints", type=Path)
    parser.add_argument("--cells",type=int,required=True)
    parser.add_argument("--check-against",type=Path)
    parser.add_argument("--face-curvature", choices=("height_circular_resolved_extension",
                        "height_circular_length_extension"), default="height_circular_resolved_extension")
    args = parser.parse_args()
    refs = json.loads(args.endpoints.read_bytes())
    ref, = [r for r in refs if r["cells_per_diameter"] == args.cells
            and r["face_curvature"] == args.face_curvature]
    data = run(args.cells, ref)
    if args.check_against:
        expected, = [r for r in json.loads(args.check_against.read_bytes())
                     if r["cells_per_diameter"] == args.cells
                     and r.get("face_curvature", "height_circular_resolved_extension") == args.face_curvature]
        compare(data, expected)
    print(json.dumps(data, indent=2, allow_nan=False))
