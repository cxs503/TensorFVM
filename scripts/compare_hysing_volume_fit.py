"""Compare three material transport reconstructions against the same external Hysing references."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_jump_consensus import measure as score


def check_cli(report, history, *, transport_reconstruction="lvira"):
    """Check the installed command at each independently supplied physical sample."""
    clock = history["time_s"]
    if (report.get("transport_reconstruction", "youngs") != transport_reconstruction
            or report["solver_time_s"] != clock[report["accepted_steps"]] or not report["samples"]):
        raise ValueError("installed solver differs from the source trajectory")
    largest = 0.
    for sample in report["samples"]:
        t = sample["time_s"]
        i = int(np.searchsorted(clock, t))
        left, right = sample["bracket_s"]
        if right != clock[i] or left not in (clock[i], clock[max(0, i-1)]) or not left <= t <= right:
            raise ValueError("invalid observation bracket")
        field = sample["observable"]
        actual = np.interp(t, clock, [x[field] for x in history["observations"]])
        reported = sample["reference"]+sample["signed_errors"]["cell_centre"]
        largest = max(largest, abs(actual-reported))
    if largest > 1.e-12:
        raise ArithmeticError("installed observations differ from archived SI values")
    return dict(samples=len(report["samples"]), max_abs_difference=float(largest))


def measure(reference, archive):
    rows = []
    for n in (8, 16):
        inputs = None
        for method in ("youngs", "elvira", "lvira"):
            path = archive/f"rt0_transport_{method}_{n}.json"
            h = json.loads(path.read_bytes())
            if (h["model"], h["case"], h["cpd"], h["time_s"][-1], h.get("transport_reconstruction", "youngs"),
                    h["relative_material_momentum"]) != ("rt0_specific_clock", 2, n, 3., method, True):
                raise ValueError(f"unexpected model, case, clock or method in {path}")
            if inputs is None:
                inputs = h["files_sha256"]
            if inputs != h["files_sha256"]:
                raise ValueError("reference input files differ between trajectories")
            stats, = score(reference, [path])
            rows.append(dict(cells=n, transport=method, steps=len(h["time_s"])-1,
                             rms_to_mean_mm_s=stats["speed_mm_s"]["solver_to_mean_rms"],
                             mean_skirt_cm2=stats["skirt_cm2"]["mean_difference"],
                             per_group={g: dict(rms_mm_s=1000*h["errors"][g]["rise_velocity_m_s"]["rms"],
                                                skirt_youngs_cm2=10000*row['skirt']['symmetric_difference_m2'],
                                                skirt_elvira_cm2=10000*h['terminal_shape_elvira'][g]['skirt']['symmetric_difference_m2'])
                                        for g,row in h["terminal_shape"].items()}))
    report = json.loads((archive/"rt0_transport_lvira_wheel_8.json").read_bytes())
    history = json.loads((archive/"rt0_transport_lvira_8.json").read_bytes())
    lines = json.loads((archive/"rt0_transport_lvira_planes.json").read_bytes())
    return dict(rows=rows, cli=check_cli(report, history), planar_cases=len(lines),
                max_planar_fraction_error=max(r["max_fraction_error"] for r in lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
