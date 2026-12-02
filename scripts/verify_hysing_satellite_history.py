"""Summarize terminal satellite area and centroid changes without bridging topology changes."""
import argparse
import json
from pathlib import Path


def terminal_episode(samples, side, reference):
    """Find the final contiguous samples with exactly one detached loop on this side."""
    track = []
    first_visible = None
    for row in samples:
        loops = [s for s in row["detached"] if
                 (s["centroid_x_m"] < .5 if side == "left" else s["centroid_x_m"] > .5)]
        if loops and first_visible is None:
            first_visible = row["time_s"]
        if len(loops) == 1:
            track.append((row["time_s"], loops[0]))
        else:
            track.clear()

    result = dict(first_visible_s=first_visible, terminal_samples=len(track))
    if not track:
        return result
    start, a = track[0]
    end, b = track[-1]
    peak_time, peak = max(track, key=lambda p: p[1]["area_m2"])
    area = reference["area_m2"]
    return dict(**result, start_s=start, end_s=end, start_area_ratio=a["area_m2"]/area,
                peak_s=peak_time, peak_area_ratio=peak["area_m2"]/area,
                end_area_ratio=b["area_m2"]/area, dx_m=b["centroid_x_m"]-a["centroid_x_m"],
                dy_m=b["centroid_y_m"]-a["centroid_y_m"],
                start_offset_y_m=a["centroid_y_m"]-reference["centroid_y_m"],
                end_offset_y_m=b["centroid_y_m"]-reference["centroid_y_m"])


def summarize(runs):
    return [dict(cells_per_diameter=r["cells_per_diameter"], switch_s=r["switch_s"],
                 affine_face=r["affine_face"], nominal_frequency_hz=r["nominal_frequency_hz"],
                 source=r["source"], files_sha256=r["files_sha256"],
                 sides={side: terminal_episode(r["samples"], side, target["reference"])
                        for side, target in r["terminal_offsets"].items()}) for r in runs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, nargs="+")
    args = parser.parse_args()
    runs = [row for f in args.histories for row in json.loads(f.read_bytes())]
    print(json.dumps(summarize(runs), indent=2, allow_nan=False))
