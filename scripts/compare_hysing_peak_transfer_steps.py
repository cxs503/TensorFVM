"""Verify the unchanged trajectory prefix and measure the effect of refining the high-transfer window."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure as consensus


def measure(reference, archive):
    results = []
    for n in (16, 24):
        stem = "rt0_matched_capillary"
        paths = [archive/f"{stem}_history_{n}.json", archive/f"{stem}_peak_window_{n}.json"]
        base, refined = [json.loads(path.read_text()) for path in paths]
        control = refined["time_refinement"]
        if (control["start_s"], control["stop_s"], control["factor"]) != (1.5, 2.25, .5):
            raise ValueError("expected half steps in the selected 1.5–2.25 s window")
        i = bisect_left(base["time_s"], 1.5)
        if (refined["time_s"][:i+1] != base["time_s"][:i+1]
                or refined["observations"][:i+1] != base["observations"][:i+1]
                or control["first_start_s"] != base["time_s"][i]
                or base["files_sha256"] != refined["files_sha256"]):
            raise ValueError("clock, physical observations or references differ before refinement")
        window = [t for t in refined["time_s"] if 1.5 <= t < 2.25]
        if len(window) != control["refined_steps"] or window[-1] != control["last_start_s"]:
            raise ValueError("recorded refined steps differ from the accepted clock")
        for label,path,history in zip(("control","half_step_window"),paths,(base,refined)):
            row, = consensus(reference,[path])
            results.append(dict(cells=n, policy=label, shared_steps=i,
                                steps=len(history["time_s"])-1, speed_rms_mm_s=row["speed_mm_s"]["solver_to_mean_rms"],
                                mean_skirt_difference_cm2=row["skirt_cm2"]["mean_difference"],
                                fixed_area_excess_cm2=row["skirt_cm2"]["excess_at_fixed_area"],
                                per_group_difference_cm2={k:1.e4*v["skirt"]["symmetric_difference_m2"]
                                                         for k,v in history["terminal_shape"].items()}))
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    result=measure(args.reference,args.archive)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
