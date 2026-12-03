"""Compare the same Hysing transport method at two adaptive time-step factors."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_hysing_centroid_feedback import ARCHIVE, compare
    from .verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors, records
else:
    from check_hysing_centroid_feedback import ARCHIVE, compare
    from verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors, records


def sensitivity(directory, full, half, *, coarse_factor=1.):
    case = full.get("case_number", 2)
    if case != half.get("case_number", 2) or (full["feedback_dt_factor"], half["feedback_dt_factor"]) != (coarse_factor, coarse_factor / 2):
        raise ValueError("supply the requested pair of successive step factors for a single material case")
    def settings(run):
        return {key: value for key, value in run.items()
                if isinstance(value, (str, float, int, bool, type(None))) and key not in ("steps", "feedback_dt_factor")}

    if settings(full) != settings(half):
        raise ValueError("time-step comparison requires identical solver settings")
    tables = {}
    for group, table, _, digests in records(directory, case):
        if not full["files_sha256"][group] == half["files_sha256"][group] == digests:
            raise ValueError(f"different published inputs for {group}")
        tables[group] = table
    result = dict(case_number=case, cpd=full["cpd"], files_sha256=full["files_sha256"],
                  source=full["source"], steps=[full["steps"], half["steps"]], methods={})
    for method in ("centroid_bands", "midpoint_carrier"):
        arms = []
        reference_rms = {}
        for label, run in (("full", full), ("half", half)):
            history = run["paired_history"]
            time = np.asarray([item["time_s"] for item in history])
            obs = [item["bubble"][method] for item in history]
            if len(time) != run["steps"] + 1 or (time[0], time[-1]) != (2., 3.):
                raise ValueError("incomplete accepted history")
            arms.append((time, obs))
            errors = integrated_history_errors(time, obs, tables)
            reference_rms[label] = {g: {field: row[field]["rms"] for field in HISTORY_FIELDS[1:]} for g,row in errors.items()}
        (times, values), (short_times, short_values) = arms
        if values[0] != short_values[0]:
            raise ValueError("different initial observations")
        fine = np.column_stack([short_times, *[[v[field] for v in short_values] for field in HISTORY_FIELDS]])
        change = integrated_history_errors(times, values, {"half": fine})["half"]
        result["methods"][method] = dict(reference_rms=reference_rms,
            time_step_rms={field: change[field]["rms"] for field in HISTORY_FIELDS[1:]})
    return result


def three_levels(directory, full, half, quarter):
    """Compare the magnitudes and directions of two successive refinements."""
    first = sensitivity(directory, full, half)
    second = sensitivity(directory, half, quarter, coarse_factor=.5)
    result = dict(case_number=first["case_number"], cpd=first["cpd"], source=first["source"],
                  files_sha256=first["files_sha256"], factors=[1., .5, .25],
                  steps=[run["steps"] for run in (full, half, quarter)], methods={})
    histories = [run["paired_history"] for run in (full, half, quarter)]
    times = [np.array([r["time_s"] for r in h]) for h in histories]
    knots = np.unique(np.concatenate(times))
    widths = np.diff(knots)
    # Two Gauss points integrate products of linear time interpolants exactly.
    nodes = (knots[1:] + knots[:-1])[:, None] / 2 + widths[:, None] * np.array([-.5, .5]) / np.sqrt(3)
    def inner(a, b):
        return float(np.sum(widths * (a*b).mean(axis=1)) / (knots[-1] - knots[0]))

    for method, arm in first["methods"].items():
        finer = second["methods"][method]
        changes = {}
        for field in HISTORY_FIELDS[1:]:
            values = [np.interp(nodes, t, [r["bubble"][method][field] for r in h])
                      for h, t in zip(histories, times)]
            a, b = values[1] - values[0], values[2] - values[1]
            norms = np.sqrt([inner(a, a), inner(b, b)])
            np.testing.assert_allclose(norms, [arm["time_step_rms"][field], finer["time_step_rms"][field]],
                                       rtol=1e-11, atol=1e-14)
            changes[field] = dict(rms=norms.tolist(), ratio=float(norms[1]/norms[0]) if norms[0] else None,
                                  cosine=inner(a, b)/float(np.prod(norms)) if all(norms) else None)
        result["methods"][method] = dict(changes=changes, reference_rms=dict(
            full=arm["reference_rms"]["full"], half=arm["reference_rms"]["half"],
            quarter=finer["reference_rms"]["half"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("half", type=Path)
    parser.add_argument("--quarter", type=Path, help="also compare the half and quarter factors over their common history")
    parser.add_argument("--check-archive", action="store_true")
    parser.add_argument("--archive", type=Path, help="compare against this archived case/grid matrix")
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in (args.full, args.half)]
    if args.quarter:
        measurement = three_levels(args.directory, *runs, json.loads(args.quarter.read_text()))
    else:
        measurement = sensitivity(args.directory, *runs)
    if args.check_archive or args.archive:
        archive = json.loads((args.archive or ARCHIVE.with_name("carrier_time_refinement.json")).read_text())
        matches = [r for r in archive if (r["case_number"], r["cpd"]) == (measurement["case_number"], measurement["cpd"])]
        if len(matches) != 1:
            parser.error("no unique archived material case and grid")
        compare(measurement, matches[0])
    print(json.dumps(measurement, indent=2, allow_nan=False))
