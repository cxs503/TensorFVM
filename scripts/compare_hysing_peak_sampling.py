"""Compare Hysing trajectory extrema before and after sampling on the reference clock."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records, SOURCE


def knots(time, lo, hi):
    if not (time[0] <= lo < hi <= time[-1]) or not np.all(np.diff(time) > 0):
        raise ValueError("invalid time range for extremum")
    return np.r_[lo, time[(lo < time) & (time < hi)], hi]


def extremum(time, values, maximise):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite observations")
    index = int(np.argmax(values) if maximise else np.argmin(values))
    return dict(time_s=float(time[index]), value=float(values[index]))


def event(time, values, reference_time, reference_values, lo, hi, maximise):
    """Both endpoints participate even when the two clocks straddle the window."""
    native = knots(time, lo, hi)
    sampled = knots(reference_time, lo, hi)
    original = extremum(native, np.interp(native, time, values), maximise)
    aligned = extremum(sampled, np.interp(sampled, time, values), maximise)
    reference = extremum(
        sampled, np.interp(sampled, reference_time, reference_values), maximise
    )
    change = aligned["value"] - original["value"]
    if (change if maximise else -change) > 1e-14:
        raise ValueError(
            "resampling increased the extremum of a piecewise-linear trajectory"
        )
    return dict(
        interval_s=[lo, hi],
        solver=original,
        solver_on_reference_clock=aligned,
        reference=reference,
        native_minus_reference=original["value"] - reference["value"],
        sampling_change=change,
        aligned_minus_reference=aligned["value"] - reference["value"],
        native_time_minus_reference_s=original["time_s"] - reference["time_s"],
    )


def measure(root, histories, *, identify_reconstruction=False):
    groups = {}
    runs = []
    for h in histories:
        case = h["case"]
        if case not in groups:
            groups[case] = list(records(root, case))
        t = np.array(h["time_s"])
        result = {}
        for name, table, _, hashes in groups[case]:
            if hashes != h["files_sha256"][name]:
                raise ValueError(f"reference digests differ for {name}")
            obs = h["observations"]
            start = h["comparison_start_s"]
            windows = [(start, 3.0)] if case == 1 else [(start, 1.5), (1.5, 3.0)]
            result[name] = dict(
                rise_speed_peaks=[
                    event(
                        t,
                        [r["rise_velocity_m_s"] for r in obs],
                        table[:, 0],
                        table[:, 4],
                        lo,
                        hi,
                        True,
                    )
                    for lo, hi in windows
                ],
                circularity_min=event(
                    t,
                    [r["circularity"] for r in obs],
                    table[:, 0],
                    table[:, 2],
                    start,
                    3.0,
                    False,
                ),
            )
        runs.append(
            dict(
                case=case,
                cpd=h["cpd"],
                pressure_link_width=h["pressure_link_width"],
                mirrored_half=h.get("mirrored_half", False),
                curvature=h.get("curvature", "height_parabola"),
                files_sha256=h["files_sha256"],
                **{key: h[key] for key in ("transport_reconstruction", "observation_reconstruction")
                   if identify_reconstruction and key in h},
                groups=result,
            )
        )
    return dict(source=SOURCE, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("histories", type=Path, nargs="+")
    p.add_argument("--check-against", type=Path)
    p.add_argument("--identify-reconstruction", action="store_true",
                   help="record transport and observation reconstruction on each trajectory")
    args = p.parse_args()
    histories = []
    for path in args.histories:
        data = json.loads(path.read_bytes())
        histories.extend(data if isinstance(data, list) else [data])
    result = measure(args.reference, histories, identify_reconstruction=args.identify_reconstruction)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
