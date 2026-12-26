"""Compare feedback time refinement from matching Case 2 warm starts at one resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors
else:
    from verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors


def satellite_flux_difference(coarse, fine):
    """Difference of two conserved gas budgets on the same physical windows."""
    def windows(method):
        return {(entry["side"], entry["margin_radii"]): entry for entry in method["window_flux_budget"]}

    def bounds(method):
        return {(entry["side"], entry["margin_radii"]): entry["bounds_m"] for entry in method["satellite_windows"]}

    if bounds(coarse) != bounds(fine):
        raise ValueError("satellite windows must cover the same cells")
    a, b = windows(coarse), windows(fine)
    if a.keys() != b.keys() or a.keys() != bounds(coarse).keys():
        raise ValueError("satellite windows must match for time refinement")
    rows = []
    for key, left in a.items():
        right = b[key]
        difference = {face: right["inward_m2"][face] - value for face, value in left["inward_m2"].items()}
        terminal = right["terminal_gas_m2"] - left["terminal_gas_m2"]
        initial = right["initial_gas_m2"] - left["initial_gas_m2"]
        residual = terminal - initial - sum(difference.values())
        if not (abs(initial) <= 1e-12 and abs(residual) <= 1e-12):
            raise ValueError("unmatched initial gas or unclosed satellite flux difference")
        rows.append(dict(side=key[0], margin_radii=key[1], inward_difference_m2=difference,
                         terminal_gas_difference_m2=terminal, balance_residual_m2=residual))
    return rows


def compare(runs):
    if len(runs) < 2:
        raise ValueError("supply at least two time-step factors")
    first = runs[0]
    branches = ("plic_donor", "moments")
    if "reconstructed_moments" in first["methods"]:
        branches += ("reconstructed_moments",)
    if first.get("compare_viscous_sdirk2"):
        branches += ("plic_donor_sdirk2", "moments_sdirk2")
    if first.get("compare_facet_gravity"):
        branches += ("plic_donor_facet_gravity", "moments_facet_gravity")
        if first["compare_facet_gravity"] == "length_weighted":
            branches += ("plic_donor_length_gravity", "moments_length_gravity")
    if first.get("donor_volume_fit"):
        branches += ("volume_fit_moments",)
    if first.get("reconstruction_weight") is not None or first.get("donor_relaxation_time_s") is not None:
        branches += ("blended_moments",)
    outputs = {"steps", "feedback_dt_factor", "methods", "paired_history", "reference_holdout",
               "reference_fragments"}
    def settings(run):
        values = {key: value for key, value in run.items() if key not in outputs}
        values.setdefault("compare_facet_gravity", False)
        values.setdefault("compare_viscous_sdirk2", False)
        values.setdefault("donor_volume_fit", None)
        values.setdefault("reconstruction_weight", None)
        values.setdefault("donor_relaxation_time_s", None)
        return values

    controls = settings(first)
    result = {"controls": controls, "runs": []}
    seen = set()
    for run in runs:
        if settings(run) != controls:
            raise ValueError("time refinement requires the same grid, source and physical settings")
        factor = run.get("feedback_dt_factor", 1.)
        if not 0. < factor <= 1.:
            raise ValueError("feedback time-step factor must be in (0, 1]")
        if factor in seen:
            raise ValueError("duplicate time-step factor")
        seen.add(factor)
        history = run["paired_history"]
        times = [row["time_s"] for row in history]
        if (len(times) != run["steps"] + 1 or times[0] != run["start_s"] or times[-1] != run["end_s"]
                or any(b <= a for a, b in zip(times, times[1:]))):
            raise ValueError("incomplete time history")
        if history[0] != first["paired_history"][0]:
            raise ValueError("time refinement requires matching warm-start observations")
        fields = ("errors", "reference_envelope", "gas_area_delta_m2", "peak_divergence_per_s")
        methods = {k: {f: run["methods"][k][f] for f in fields} for k in branches}
        for name, method in methods.items():
            budget = run["methods"][name].get("row_constrained_area")
            if budget is not None:
                method["row_constrained_area"] = {key: budget[key] for key in (
                    "fixed_total_floor_m2", "row_inventory_penalty_m2",
                    "lateral_placement_penalty_m2", "observed_mean_l1_m2")}
        result["runs"].append(dict(feedback_dt_factor=factor, time_s=times, methods=methods))
    result["runs"].sort(key=lambda row: row["feedback_dt_factor"], reverse=True)
    ordered = sorted(runs, key=lambda row: row.get("feedback_dt_factor", 1.), reverse=True)
    differences = []
    for coarse, fine in zip(ordered, ordered[1:]):
        a, b = coarse["paired_history"], fine["paired_history"]
        times = [row["time_s"] for row in a]
        errors = {}
        for method in branches:
            observations = [row["bubble"][method] for row in a]
            table = np.asarray([[row["time_s"], *(row["bubble"][method][field] for field in HISTORY_FIELDS)]
                                for row in b])
            errors[method] = integrated_history_errors(times, observations, {"fine": table})["fine"]
        flux = {name: satellite_flux_difference(coarse["methods"][name], fine["methods"][name])
                for name in branches if all("window_flux_budget" in r["methods"][name] for r in (coarse, fine))}
        differences.append(dict(coarse_factor=coarse.get("feedback_dt_factor", 1.),
                                fine_factor=fine["feedback_dt_factor"], methods=errors,
                                **({"satellite_flux_differences": flux} if flux else {})))
    result["successive_trajectory_differences"] = differences
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(path.read_text()) for path in args.runs]), indent=2, allow_nan=False))
