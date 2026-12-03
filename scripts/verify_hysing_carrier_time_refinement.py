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


def sensitivity(directory, full, half):
    case = full.get("case_number", 2)
    if case != half.get("case_number", 2) or (full["feedback_dt_factor"], half["feedback_dt_factor"]) != (1., .5):
        raise ValueError("supply the full-step and half-step runs from the same material case")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("half", type=Path)
    parser.add_argument("--check-archive", action="store_true")
    parser.add_argument("--archive", type=Path, help="compare against this archived case/grid matrix")
    args = parser.parse_args()
    measurement = sensitivity(args.directory, json.loads(args.full.read_text()), json.loads(args.half.read_text()))
    if args.check_archive or args.archive:
        archive = json.loads((args.archive or ARCHIVE.with_name("carrier_time_refinement.json")).read_text())
        matches = [r for r in archive if (r["case_number"], r["cpd"]) == (measurement["case_number"], measurement["cpd"])]
        if len(matches) != 1:
            parser.error("no unique archived material case and grid")
        compare(measurement, matches[0])
    print(json.dumps(measurement, indent=2, allow_nan=False))
