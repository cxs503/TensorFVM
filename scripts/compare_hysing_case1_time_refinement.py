"""Check independent Case 1 reference errors and successive temporal differences."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_trajectory_spread import mean_square, measure as external_scores


def successive_rms(a, b, field):
    times = np.union1d(a["time_s"], b["time_s"])
    times = np.union1d(times[times > .01], [.01])
    def interp(h):
        return np.interp(times, h["time_s"], [r[field] for r in h["observations"]])
    return float(np.sqrt(mean_square(times, interp(a) - interp(b))))


def measure(reference, archive):
    rows = []
    for n in (8, 16):
        histories = []
        for factor, tag in ((1., ""), (.5, "_half"), (.25, "_quarter")):
            name = f"case1_height_circular_resolved_extension{tag}_history_{n}.json"
            h = json.loads((archive / name).read_bytes())
            steps = len(h["time_s"]) - 1
            refine = h.get("time_refinement", {})
            if ((h["case"], h["cpd"], h["model"], h["curvature"], h["time_s"][0], h["time_s"][-1])
                    != (1, n, "rt0_capillary", "height_circular_resolved_extension", 0., 3.)):
                raise ValueError(f"incompatible benchmark in {name}")
            if refine.get("factor", 1.) != factor or (factor < 1. and
                    (refine["start_s"], refine["stop_s"], refine["refined_steps"]) != (0., 3., steps)):
                raise ValueError(f"inconsistent timestep refinement in {name}")
            histories.append(h)
        scores = external_scores(reference, histories)["runs"]
        for i, (h,s) in enumerate(zip(histories, scores, strict=True)):
            row = dict(cells=n, step_factor=(1., .5, .25)[i], steps=len(h["time_s"])-1,
                       reference_speed_rms_mm_s=1000*s["fields"]["rise_velocity_m_s"]["solver_to_mean_rms"],
                       reference_height_rms_mm=1000*s["fields"]["centroid_y_m"]["solver_to_mean_rms"],
                       reference_outline_cm2={g:1e4*v["full"]["symmetric_difference_m2"]
                                              for g,v in h["terminal_shape"].items()})
            if i:
                row["successive_speed_rms_mm_s"] = 1000*successive_rms(histories[i-1], h, "rise_velocity_m_s")
                row["successive_height_rms_mm"] = 1000*successive_rms(histories[i-1], h, "centroid_y_m")
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
