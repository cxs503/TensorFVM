"""Measure centroid displacement and time-integrated gas speed on the same late window."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_peak_sampling import knots
from scripts.verify_hysing_featflow import SOURCE, records
from tensorfvm.twophase_gap.hysing_gate import compute_terminal_velocity


def observe(time, height, speed, duration, *, end=3.):
    start = end-duration
    t = knots(time, start, end)
    samples = np.interp(t, time, speed)
    mean = float(np.sum(np.diff(t)*(samples[:-1]+samples[1:])*.5)/duration)
    # Some published tables extend beyond the benchmark endpoint.
    end_times = np.r_[time[time < end], end]
    trace = [dict(time=float(x), yc=float(y)) for x,y in
             zip(end_times, np.interp(end_times, time, height), strict=True)]
    centroid = compute_terminal_velocity(trace, window_duration=duration)
    return dict(start_s=start, end_s=end, centroid_speed_m_s=centroid, gas_speed_m_s=mean,
                centroid_minus_gas_m_s=centroid-mean)


def measure(root, histories, *, identify_reconstruction=False):
    groups = {c:list(records(root, c)) for c in {h["case"] for h in histories}}
    rows = []
    for h in histories:
        time = np.asarray(h["time_s"])
        if time[0] != 0. or time[-1] != 3.:
            raise ValueError("expected a full 0–3 s trajectory")
        height = np.asarray([r["centroid_y_m"] for r in h["observations"]])
        speed = np.asarray([r["rise_velocity_m_s"] for r in h["observations"]])
        sample_start = -max(2,len(time)//4)
        sample_mean = (height[-1]-height[sample_start])/(time[-1]-time[sample_start])
        for duration in (.75, .375):
            solver = observe(time,height,speed,duration)
            refs = {}
            for name,table,_,hashes in groups[h["case"]]:
                if hashes != h["files_sha256"][name]:
                    raise ValueError("source digests disagree")
                reference = observe(table[:,0],table[:,3],table[:,4],duration)
                refs[name] = dict(reference=reference,
                                  centroid_error_m_s=solver["centroid_speed_m_s"]-reference["centroid_speed_m_s"],
                                  gas_speed_error_m_s=solver["gas_speed_m_s"]-reference["gas_speed_m_s"])
            rows.append(dict(case=h["case"],cpd=h["cpd"],width=h["pressure_link_width"],
                             curvature=h.get("curvature","height_parabola"),mirrored_half=h.get("mirrored_half",False),
                             accepted_steps=len(time)-1, duration_s=duration, solver=solver, groups=refs,
                             **({"transport_reconstruction": h.get("transport_reconstruction", "youngs")}
                                if identify_reconstruction else {}),
                             sample_quarter_start_s=float(time[sample_start]),
                             sample_quarter_centroid_speed_m_s=float(sample_mean), files_sha256=h["files_sha256"]))
    return dict(source=SOURCE, runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("histories", nargs="+", type=Path)
    p.add_argument("--check-against", type=Path)
    p.add_argument("--identify-reconstruction", action="store_true",
                   help="include the transport reconstruction method for each run")
    args = p.parse_args()
    histories = []
    for path in args.histories:
        data = json.loads(path.read_bytes())
        histories.extend(data if isinstance(data, list) else [data])
    result = measure(args.reference, histories, identify_reconstruction=args.identify_reconstruction)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
