"""Check Hysing gas area against the analytical disk and terminal reference polygons."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_hysing_featflow import closed_traces, GROUPS, SOURCE, contour_area
from scripts.verify_hysing_reference_grid import cell_fractions

DISK = math.pi / 16


def area_history(time, area):
    if np.all(area == 0):
        return None  # Published MooNMD tables have no usable area column.
    if not np.isfinite(area).all() or np.any(area <= 0) or np.any(np.diff(time) <= 0):
        raise ValueError("expected positive finite areas on an increasing clock")
    end = min(3., float(time[-1]))
    endpoint = float(np.interp(end, time, area))
    samples = np.r_[area[time < end], endpoint]
    return dict(first_s=float(time[0]), last_s=end, first_offset_cm2=float((area[0]-DISK)*1e4),
                end_offset_cm2=(endpoint-DISK)*1e4,
                end_minus_first_cm2=float((endpoint-area[0])*1e4),
                peak_abs_drift_from_first_cm2=float(np.max(abs(samples-area[0]))*1e4))


def measure(root, archive):
    manifest = json.loads((archive/"published_refinement.json").read_bytes())
    cases = []
    for case in manifest["cases"]:
        history = archive/case["history"]
        if hashlib.sha256(history.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError("solver history has changed")
        run = json.loads(history.read_bytes())
        model = area_history(np.asarray(run["time_s"]), np.array([r["area_m2"] for r in run["observations"]]))
        groups = {}
        for name in GROUPS:
            rows = []
            files = case["groups"][name]["files_sha256"]
            for filename, digest in sorted(files.items()):
                path = root/"quantities"/filename
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"changed quantities table {filename}")
                table = np.loadtxt(path)
                stats = area_history(table[:,0], table[:,1])
                row = dict(table=filename, table_sha256=digest, history=stats)
                # MooNMD publishes only its finest terminal contour for each case.
                if name != "MooNMD" or filename.endswith("l4.txt"):
                    shape = root/"shape"/(path.stem+"s.txt")
                    lines = closed_traces(np.loadtxt(shape))
                    polygon = float(cell_fractions(lines, 16, 32, 1/16, 1/16).sum()) / 256
                    shoelace = sum(contour_area(line) for line in lines)
                    if abs(polygon-shoelace) > 1e-10:
                        raise ValueError(f"independent polygon areas disagree for {shape.name}")
                    offset = (polygon-DISK)*1e4
                    row["shape"] = dict(file=shape.name, sha256=hashlib.sha256(shape.read_bytes()).hexdigest(),
                                        offset_cm2=offset, components=len(lines),
                                        minus_table_cm2=(offset-stats["end_offset_cm2"]) if stats else None)
                rows.append(row)
            groups[name] = rows
        cases.append(dict(case=run["case"], solver_history=history.name, solver_sha256=case["sha256"],
                          cells_per_diameter=run["cpd"], solver=model, groups=groups))
    return dict(source=SOURCE, exact_area_m2=DISK, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.source, args.archive), indent=2, allow_nan=False))
