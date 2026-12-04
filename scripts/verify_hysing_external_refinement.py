"""Compare adjacent published Hysing levels and a solver history on identical SI intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.compare_hysing_peak_sampling import knots
from scripts.verify_hysing_featflow import GROUPS, SOURCE
from scripts.verify_hysing_trajectory_spread import mean_square


def table_difference(a, b, lo, hi):
    t = np.union1d(knots(a[:, 0], lo, hi), knots(b[:, 0], lo, hi))
    out = {}
    for j, name, scale in [(1, "speed_mm_s", 1000.), (2, "height_mm", 1000.), (3, "circularity", 1.)]:
        diff = np.interp(t, a[:, 0], a[:, j]) - np.interp(t, b[:, 0], b[:, j])
        out[name] = float(scale * np.sqrt(mean_square(t, diff)))
    return out


def measure(directory, path):
    raw = path.read_bytes()
    history = json.loads(raw)
    case = history["case"]
    levels = ((4, 7 if case == 1 else 8), (1, 3), (1 if case == 1 else 2, 4))
    solver = np.column_stack([history["time_s"], *[
        [r[k] for r in history["observations"]] for k in ("rise_velocity_m_s", "centroid_y_m", "circularity")]])
    groups = {}
    for idx, (name, (first, last)) in enumerate(zip(GROUPS, levels), 1):
        tables = []
        hashes = {}
        for level in range(first, last + 1):
            filename = f"c{case}g{idx}l{level}.txt"
            data = directory / filename
            hashes[filename] = hashlib.sha256(data.read_bytes()).hexdigest()
            values = np.loadtxt(data)
            if values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
                raise ValueError(f"invalid quantities file {filename}")
            tables.append(values[:, [0, 4, 3, 2]])
        if hashes[filename] != history["files_sha256"][name][filename]:
            raise ValueError("finest reference and solver archive use different inputs")
        rows = []
        for level, (coarse, fine) in enumerate(zip(tables, tables[1:]), first):
            for start, stop in ((.0125, 1.5), (1.5, 3.)):
                end = min(stop, coarse[-1,0], fine[-1,0], solver[-1,0])
                rows.append(dict(levels=[level, level+1], interval_s=[start, end],
                                 complete_window=bool(end == stop),
                                 reference_step_rms=table_difference(coarse, fine, start, end),
                                 solver_to_fine_rms=table_difference(solver, fine, start, end)))
        groups[name] = dict(files_sha256=hashes, pairs=rows)
    return dict(case=case, cells_per_diameter=history["cpd"], history=path.name,
                sha256=hashlib.sha256(raw).hexdigest(), groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantities", type=Path)
    parser.add_argument("histories", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(source=SOURCE, cases=[measure(args.quantities, p) for p in args.histories]),
                     indent=2, allow_nan=False))
