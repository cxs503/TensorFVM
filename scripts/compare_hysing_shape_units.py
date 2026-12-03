"""Compare SI-converted shape observations with disk geometry and FEATFLOW histories."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .check_hysing_centroid_feedback import compare
    from .verify_hysing_featflow import SOURCE, records
else:
    from check_hysing_centroid_feedback import compare
    from verify_hysing_featflow import SOURCE, records


def summarize(report, directory, *, include_failed=False):
    if (not report["passed"] and not include_failed) or not report["exact_disc"] or report["vof_scheme"] != "plic":
        raise ValueError("expected completed paired PLIC runs with exact disk fractions")
    rows = []
    for run in report["runs"]:
        if not include_failed and (not run["passed"] or run["time_s"] != run["requested_duration_s"]):
            raise ValueError("paired run did not reach its requested time")
        if not 0 < run["time_s"] <= run["requested_duration_s"]:
            raise ValueError("invalid last accepted SI time")
        start = run["initial_plic_gas_shape_si"]
        # The exact variance of a uniformly filled disk in either axis is R²/4.
        disk_variance = .25**2 / 4
        errors = {key: start[key] - disk_variance for key in ("gas_variance_x", "gas_variance_y")}
        observations = run["final_observables"]
        references = {}
        for name, history, _, hashes in records(directory, run["case"]):
            t = run["time_s"]
            if not history[0, 0] <= t <= history[-1, 0]:
                raise ValueError(f"{name} does not cover {t} s")
            values = {}
            for col, field in enumerate(("volume", "circularity", "yc", "rise_velocity"), 1):
                if field == "volume" and not np.any(history[:, col]):
                    values[field] = dict(reference=None, si_minus_reference=None, unit=observations[field]["unit"])
                    continue
                ref = float(np.interp(t, history[:, 0], history[:, col]))
                values[field] = dict(reference=ref, si_minus_reference=observations[field]["si"] - ref,
                                     unit=observations[field]["unit"])
            references[name] = dict(files_sha256=hashes, observables=values)
        status = dict(unit_checks_passed=run["passed"], requested_duration_s=run["requested_duration_s"]) if include_failed else {}
        rows.append(dict(**status, case=run["case"], cpd=run["cells_per_diameter"], time_s=run["time_s"],
                         disk_variance_m2=disk_variance, initial_variance_error_m2=errors,
                         final_observables=observations, groups=references))
    return dict(source=SOURCE, runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--include-failed", action="store_true", help="compare the last accepted SI state even when unit checks fail")
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.report.read_text()), args.directory, include_failed=args.include_failed)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
