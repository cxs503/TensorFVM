"""Measure first upward centroid passages using native piecewise-linear Hysing histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records


def first_passages(time, centroid, speed, heights):
    if not len(time) == len(centroid) == len(speed) or len(time) < 2:
        raise ValueError("expected paired time, centroid and speed samples")
    if any(not math.isfinite(v) for column in (time, centroid, speed) for v in column):
        raise ValueError("nonfinite sample")
    if any(b <= a for a, b in zip(time, time[1:])):
        raise ValueError("expected strictly increasing time")
    result = []
    for height in heights:
        if not math.isfinite(height) or height <= centroid[0]:
            raise ValueError("height must exceed the first observed centroid")
        for i in range(1, len(time)):
            if centroid[i-1] < height <= centroid[i]:
                w = (height - centroid[i-1]) / (centroid[i] - centroid[i-1])
                result.append(dict(height_m=height, time_s=time[i-1]+w*(time[i]-time[i-1]),
                                   speed_m_s=speed[i-1]+w*(speed[i]-speed[i-1])))
                break
        else:
            raise ValueError(f"height {height} m was never reached")
    return result


def measure(directory, paths, heights):
    refs = {}
    hashes = {}
    for group, table, _, digests in records(directory, 2):
        hashes[group] = digests
        refs[group] = first_passages(table[:, 0], table[:, 3], table[:, 4], heights)
    runs = []
    for path in paths:
        raw = path.read_bytes()
        h = json.loads(raw)
        if h["case"] != 2 or h["files_sha256"] != hashes:
            raise ValueError("expected a Case 2 history computed against the supplied references")
        obs = h["observations"]
        events = first_passages(h["time_s"], [v["centroid_y_m"] for v in obs],
                                [v["rise_velocity_m_s"] for v in obs], heights)
        for i, event in enumerate(events):
            event["errors"] = {
                group: dict(arrival_ms=1000*(event["time_s"]-rows[i]["time_s"]),
                            speed_mm_s=1000*(event["speed_m_s"]-rows[i]["speed_m_s"]))
                for group, rows in refs.items()
            }
        runs.append(dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(), cells=h["cpd"],
                         step_significand_bits=h.get("step_significand_bits"), events=events))
    return dict(reference_files_sha256=hashes, references=refs, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("histories", nargs="+", type=Path)
    p.add_argument("--heights", nargs="+", type=float, default=[.6, .8, 1., 1.1])
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    out = measure(args.directory, args.histories, args.heights)
    if args.check_against:
        compare(out, json.loads(args.check_against.read_bytes()))
    print(json.dumps(out, indent=2, allow_nan=False))
