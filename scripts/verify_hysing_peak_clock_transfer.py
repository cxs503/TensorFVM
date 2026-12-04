"""Transfer the measured first-peak clock offset to the second Hysing speed peak."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.compare_hysing_peak_sampling import extremum, knots
from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_trajectory_spread import mean_square


def peak(time, speed, start, end):
    grid = knots(time, start, end)
    return extremum(grid, np.interp(grid, time, speed), True)["time_s"]


def rms_mm_s(time, speed, ref_time, reference, start, end, shift):
    moved = time + shift
    grid = np.union1d(knots(moved, start, end), knots(ref_time, start, end))
    error = np.interp(grid, moved, speed) - np.interp(grid, ref_time, reference)
    return float(1000 * np.sqrt(mean_square(grid, error)))


def compare_clocks(time, speed, ref_time, reference):
    rows = []
    for search, score in [((.01, 1.5), (.25, 1.25)), ((1.5, 3.), (1.75, 2.75))]:
        native = peak(time, speed, *search)
        target = peak(ref_time, reference, *search)
        shift = target - native
        first_shift = rows[0]["shift_s"] if rows else shift
        rows.append(dict(search_s=search, score_s=score, solver_peak_s=native,
                         reference_peak_s=target, shift_s=shift,
                         physical_rms_mm_s=rms_mm_s(time, speed, ref_time, reference, *score, 0.),
                         first_shift_rms_mm_s=rms_mm_s(time, speed, ref_time, reference, *score, first_shift),
                         local_shift_rms_mm_s=rms_mm_s(time, speed, ref_time, reference, *score, shift)))
    return rows


def measure(root, paths):
    groups = list(records(root, 2))
    runs = []
    for path in paths:
        raw = path.read_bytes()
        run = json.loads(raw)
        if run["case"] != 2 or any(run["files_sha256"][name] != digest for name, _, _, digest in groups):
            raise ValueError("expected a case 2 trajectory with matching external data")
        t = np.asarray(run["time_s"])
        v = np.array([r["rise_velocity_m_s"] for r in run["observations"]])
        pairs = {name: compare_clocks(t, v, data[:, 0], data[:, 4]) for name, data, _, _ in groups}
        runs.append(dict(history=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                         cells_per_diameter=run["cpd"], groups=pairs))
    return dict(source=SOURCE, reference_sha256={name: d for name, _, _, d in groups}, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("histories", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.reference_dir, args.histories), indent=2, allow_nan=False))
