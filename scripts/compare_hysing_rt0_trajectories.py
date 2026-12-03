"""Compare RT0 gravity and capillary work on matched, independently stepped full tanks."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare


def measure(directory, grids):
    result = []
    for cells in grids:
        for model in ("rt0", "rt0_subcells2", "rt0_capillary", "rt0_subcells2_capillary"):
            history = json.loads((directory / f"{model}_history_{cells}.json").read_text())
            paired, = json.loads((directory / f"{model}_units_{cells}.json").read_text())
            run = paired["run"]
            if (history["model"] != model or paired["model"] != model or history["cpd"] != cells
                    or run["cells_per_diameter"] != cells or run["case"] != 2 or history["case"] != 2
                    or history["time_s"][-1] != 3. or run["time_s"] != 3. or history.get("mirrored_half", False)
                    or history["comparison_start_s"] != .01):
                raise ValueError("expected matching three-second full-tank Case 2 trajectories")
            groups = {}
            for name, ref in paired["reference"]["runs"][0]["groups"].items():
                if ref["files_sha256"] != history["files_sha256"][name]:
                    raise ValueError("the paired and independent SI reference files differ")
                vel = history["errors"][name]["rise_velocity_m_s"]
                skirt = history["terminal_shape"][name]["skirt"]
                groups[name] = dict(speed_rms_mm_s=1e3*vel["rms"], terminal_speed_offset_mm_s=1e3*vel["terminal_signed"],
                                    skirt_area_difference_cm2=1e4*skirt["symmetric_difference_m2"],
                                    skirt_jaccard=skirt["geometric_jaccard"])
            result.append(dict(model=model, cells_per_diameter=cells, si_steps=len(history["time_s"])-1,
                               unit_gate=run["passed"], unit_errors=run["max_conversion_errors"],
                               first_field_crossings=run["first_field_crossings"], groups=groups))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--grids", type=int, nargs="+", default=[8,16])
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    rows = measure(args.directory, args.grids)
    if args.check_against:
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
