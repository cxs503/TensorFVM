"""Compare full-step coupled centroid-band Hysing runs on successive spatial grids."""
import argparse
import json
from pathlib import Path


if __package__:
    from .check_hysing_centroid_feedback import observations, ARCHIVE
else:
    from check_hysing_centroid_feedback import observations, ARCHIVE


def summarize(run, contours):
    if not (run["paired_phase"] and run["material_transport"] and run["exact_disc"] and
            run["affine_phase_velocity"] and run["transport_donor_moment"] and
            run["phase_curvature"] == "height_parabola" and run["feedback_dt_factor"] == 1. and
            set(run["methods"]) == {"baseline","plic_donor","moments","centroid_bands"}):
        raise ValueError("expected the matched four-branch full-step benchmark")
    row = observations(run)
    result = dict(cells_per_diameter=row["cpd"], accepted_steps=row["steps"],
                  start_s=row["start_s"], end_s=row["end_s"], methods={})
    for method in ("moments","centroid_bands"):
        arm = row["methods"][method]
        measured = arm["terminal_rise_observations"]["subcell"]["rise_velocity_m_s"]
        area = run["paired_history"][-1]["bubble"][method]["area_m2"]
        groups = {}
        for group, terminal in contours["groups"].items():
            if row["files_sha256"][group] != terminal["files_sha256"]:
                raise ValueError(f"{group} reference input digests differ")
            ref_area = terminal["area_m2"]
            speed_ref = arm["terminal_rise_observations"]["published"][group]["rise_velocity_m_s"]
            distance = arm["errors"][group]["area_l1_m2"]
            # 2 min(a,b) = a+b-|a-b|, valid for fractional occupations too.
            common = .5*(area+ref_area-distance)
            union = common+distance
            if common < -1e-12 or common > min(area,ref_area)+1e-12:
                raise ValueError(f"inconsistent area and L1 distance for {group}")
            groups[group] = dict(reference_area_m2=ref_area, reference_speed_m_s=speed_ref,
                                 area_l1_m2=distance, relative_area_l1=distance/ref_area,
                                 common_m2=common, union_m2=union, grid_jaccard=common/union,
                                 relative_speed_error=(measured-speed_ref)/speed_ref)
        result["methods"][method] = dict(area_m2=area, rise_m_s=measured,
                                         gas_area_drift_m2=arm["gas_area_delta_m2"], groups=groups)
    return result


def study(runs, contours):
    rows = sorted((summarize(run, contours) for run in runs), key=lambda r:r["cells_per_diameter"])
    if len(rows) < 2 or any(b["cells_per_diameter"] != 2*a["cells_per_diameter"] for a,b in zip(rows,rows[1:])):
        raise ValueError("supply distinct successive two-fold refinements")
    if any(run["source"] != contours["source"] for run in runs):
        raise ValueError("reference source must match across grids")
    return dict(source=contours["source"], files_sha256={g:d["files_sha256"] for g,d in contours["groups"].items()},grids=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    data = [json.loads(p.read_text()) for p in args.runs]
    contours = json.loads(ARCHIVE.with_name("projected_native_moments64.json").read_text())
    print(json.dumps(study(data, contours), indent=2, allow_nan=False))
