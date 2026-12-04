"""Compare the speed and spatial skirt recall of fixed RT0 capillary face work."""
import argparse
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_skirt_coverage import measure as skirt_coverage
from scripts.verify_hysing_trajectory_spread import measure as trajectory_spread


def measure(reference, archive):
    paths = []
    histories = []
    for n in (8, 16):
        for kind in ("height_parabola", "height_circular", "height_circular_extended"):
            suffix = "" if kind == "height_parabola" else f"_{kind}"
            path = archive / f"rt0_capillary{suffix}_history_{n}.json"
            record = json.loads(path.read_bytes())
            if (record["case"], record["cpd"], record["model"], record.get("curvature", "height_parabola"),
                    record["time_s"][-1]) != (2, n, "rt0_capillary", kind, 3.):
                raise ValueError(f"incompatible trajectory in {path}")
            if any(record.get(option) for option in ("mixed_cell_weighting", "relative_material_momentum",
                                                     "mirrored_half", "pressure_refinement")):
                raise ValueError(f"incompatible force weighting, momentum or grid in {path}")
            paths.append(path)
            histories.append(record)
    speeds = trajectory_spread(reference, histories)["runs"]
    geometry = skirt_coverage(reference, paths)["runs"]
    rows = []
    for trajectory, shape, source in zip(speeds, geometry, paths, strict=True):
        groups = shape["groups"]
        rows.append(dict(history=source.name, cells=shape["cells"], curvature=trajectory["curvature"],
                         speed_rms_mm_s=1000*trajectory["fields"]["rise_velocity_m_s"]["solver_to_mean_rms"],
                         mean_skirt_difference_cm2=sum(r["missed_cm2"]+r["extra_cm2"] for r in groups.values())/len(groups),
                         skirt_by_group=groups))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.reference, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
