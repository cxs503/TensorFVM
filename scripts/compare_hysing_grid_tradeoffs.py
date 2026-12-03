"""Compare speed and skirt geometry on two matched grids for archived RT0 Case 2 runs."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_polygon_consensus import measure as polygon_consensus
from scripts.verify_hysing_trajectory_spread import measure as speed_consensus


HISTORIES = (
    "rt0_history", "rt0_subcells2_history", "rt0_capillary_history", "rt0_subcells2_capillary_history",
    "coupled_stokes_face_work", "coupled_stokes_interface_jump", "coupled_subcell_stokes_face_work",
    "coupled_subcell_stokes_interface_jump", "rt0_subface_transport_history", "rt0_specific_clock_history",
    "rt0_planar_stokes_history", "rt0_transport_elvira", "rt0_retained_velocity_history",
)


def dominated_by(rows):
    """Minimize speed/area errors and maximize mean and worst-group reference coverage."""
    scores = {r["history"]: tuple(round(v, 8) for v in
                                   (r["speed_mm_s"], r["skirt_cm2"], -r["min_coverage_pct"], -r["mean_coverage_pct"])) for r in rows}
    return {name: [other for other, z in scores.items() if z != values and
                   all(a <= b for a, b in zip(z, values))] for name, values in scores.items()}


def measure(ref, folder, histories=HISTORIES):
    fields, files, digests = [], [], {}
    for name in histories:
        for cells in (8, 16):
            filename = f"{name}_{cells}.json"
            raw = (folder/filename).read_bytes()
            row = json.loads(raw)
            if (row["case"] != 2 or row["cpd"] != cells or row.get("mirrored_half") or
                    row["comparison_start_s"] != .01 or row["time_s"][-1] != 3.):
                raise ValueError(f"{filename} is not a matched full-domain trajectory")
            fields.append(row)
            files.append((name, filename))
            digests[filename] = hashlib.sha256(raw).hexdigest()
    speeds = speed_consensus(ref, fields)["runs"]
    shapes = polygon_consensus(ref, fields)
    targets = shapes["regions"]["skirt"]["reference_m2"]
    rows = []
    for (name, filename), h, speed, shape in zip(files, fields, speeds, shapes["comparisons"]):
        signal = speed["fields"]["rise_velocity_m_s"]
        skirt = shape["regions"]["skirt"]
        coverage = {g: 100*h["terminal_shape"][g]["skirt"]["common_m2"]/a for g, a in targets.items()}
        if min(coverage.values()) < -1e-8 or max(coverage.values()) > 100.+1e-8:
            raise ValueError(f"invalid skirt coverage in {filename}")
        rows.append(dict(history=name, file=filename, cells=h["cpd"], steps=len(h["time_s"])-1,
                         speed_mm_s=1e3*signal["solver_to_mean_rms"], skirt_cm2=1e4*skirt["mean_difference_m2"],
                         simulated_cm2=1e4*skirt["simulated_m2"], coverage_pct=coverage,
                         min_coverage_pct=min(coverage.values()), mean_coverage_pct=sum(coverage.values())/len(coverage)))
    worst = []
    for name in histories:
        pair = [r for r in rows if r["history"] == name]
        worst.append(dict(history=name, speed_mm_s=max(r["speed_mm_s"] for r in pair),
                          skirt_cm2=max(r["skirt_cm2"] for r in pair),
                          min_coverage_pct=min(r["min_coverage_pct"] for r in pair),
                          mean_coverage_pct=min(r["mean_coverage_pct"] for r in pair)))
    groups = [[r for r in rows if r["cells"] == n] for n in (8, 16)] + [worst]
    for group in groups:
        dominators = dominated_by(group)
        for r in group:
            r["dominated_by"] = dominators[r["history"]]
    return dict(interval_s=[.01, 3.], skirt_cut_m=13/16, reference_files_sha256=shapes["reference_files_sha256"],
                histories_sha256=digests, reference_skirt_cm2={g:1e4*a for g,a in targets.items()},
                reference_speed_floor_mm_s=1e3*speeds[0]["fields"]["rise_velocity_m_s"]["reference_rms_floor"],
                reference_skirt_floor_cm2=1e4*shapes["comparisons"][0]["regions"]["skirt"]["unconstrained_floor_m2"],
                per_grid=rows, worst_across_grids=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.references, args.archive)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
