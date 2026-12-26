"""Read full-tank trajectories and put Case 2 unit, speed and skirt errors on matched grids."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare


def collect(directory, grids):
    rows = []
    for n in grids:
        pair, = json.loads((directory / f"bounded_case2_density_{n}.json").read_text())
        unit = pair["run"]
        if (pair["model"] != "plic_bounded" or unit["case"] != 2 or unit["time_s"] != 3.
                or unit["cells_per_diameter"] != n):
            raise ValueError("unexpected paired trajectory")
        groups = {}
        for model in ("arithmetic", "plic_bounded"):
            h = json.loads((directory / f"bounded_case2_shape_{n}_{model}.json").read_text())
            if (h["model"] != model or h["case"] != 2 or h["cpd"] != n or h["time_s"][-1] != 3.
                    or h.get("mirrored_half", False) or h["comparison_start_s"] != .01):
                raise ValueError("expected a complete full-tank Case 2 trajectory")
            for name, ref in pair["reference"]["runs"][0]["groups"].items():
                if h["files_sha256"][name] != ref["files_sha256"]:
                    raise ValueError("independent reference files differ")
                skirt = h["terminal_shape"][name]["skirt"]
                speed = h["errors"][name]["rise_velocity_m_s"]
                groups.setdefault(name, {})[model] = dict(
                    speed_rms_mm_s=1e3 * speed["rms"], terminal_offset_mm_s=1e3 * speed["terminal_signed"],
                    skirt_difference_cm2=1e4 * skirt["symmetric_difference_m2"],
                    skirt_jaccard=skirt["geometric_jaccard"],
                )
        rows.append(dict(cells_per_diameter=n, unit_gate=unit["passed"],
                         peak_conversion_errors=unit["max_conversion_errors"], groups=groups))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--grids", type=int, required=True, nargs="+")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = collect(args.directory, args.grids)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
