"""Check a Hysing coupled-centroid run against its archived terminal observations."""
import argparse
import json
import math
from pathlib import Path

ARCHIVE = (Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts"
           / "leg_hysing/coupled_centroid_feedback.json")


def observations(run):
    first = run["paired_history"][0]
    assert first["time_s"] == run["start_s"] == 2.0
    assert run["end_s"] == run["paired_history"][-1]["time_s"] == 3.0
    assert len(run["paired_history"]) == run["steps"] + 1
    methods = ["moments", "centroid_bands"]
    if "midpoint_carrier" in run["methods"]:
        methods.append("midpoint_carrier")
    for field in ("bubble", "window_fluxes", "methods"):
        assert all(first[field]["moments"] == first[field][key] for key in methods), field
    row = {key: run[key] for key in ("cpd", "feedback_dt_factor", "start_s", "end_s", "steps",
                                       "source", "files_sha256", "initial_gas_area_m2")}
    if "case_number" in run:
        row["case_number"] = run["case_number"]
    row["methods"] = {}
    for key in methods:
        arm = run["methods"][key]
        row["methods"][key] = {name: arm[name] for name in
                               ("errors", "terminal_rise_observations", "fragments",
                                "peak_divergence_per_s", "gas_area_delta_m2", "window_flux_budget")}
        if run.get("case_number", 2) == 1:
            terminal = run["paired_history"][-1]["bubble"][key]
            row["methods"][key]["circularity"] = terminal["circularity"]
            row["methods"][key]["circularity_reference"] = {
                group: history["circularity"]["terminal_reference"]
                for group, history in arm["trajectory_errors"].items()
            }
        if "motion_budget" in arm:
            budget = arm["motion_budget"]
            assert abs(budget["mass_balance_defect_m"]) < 1e-10, key
            assert budget["max_step_mass_balance_defect_m"] < 1e-10, key
            row["methods"][key]["motion_budget"] = budget
            row["methods"][key]["reference_motion"] = {
                group: history["centroid_y_m"]["kinematic_balance"]["reference"]
                for group, history in arm["trajectory_errors"].items()
            }
        assert abs(arm["gas_area_delta_m2"]) < 1e-10, key
        assert all(abs(w["total_balance_residual_m2"]) < 1e-10 for w in arm["window_flux_budget"]), key
    row["difference_from_moments"] = run["methods"]["centroid_bands"]["difference_from_moments"]
    if "midpoint_carrier" in methods:
        row["difference_from_centroid_bands"] = run["methods"]["midpoint_carrier"]["difference_from_centroid_bands"]
    return row


def compare(actual, expected, path="run"):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key, value in expected.items():
            compare(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-7), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="archived observations for this study")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    archive = json.loads(args.archive.read_text())
    for file in args.runs:
        row = observations(json.loads(file.read_text()))
        matches = [entry for entry in archive if (entry.get("case_number", 2), entry["cpd"], entry["feedback_dt_factor"]) ==
                   (row.get("case_number", 2), row["cpd"], row["feedback_dt_factor"])]
        if len(matches) != 1:
            parser.error(f"No unique archived grid and time step match for {file}")
        compare(row, matches[0])
        print(f"{file}: terminal measures, source digests and window balances match")
