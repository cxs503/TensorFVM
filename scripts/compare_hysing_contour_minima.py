"""Compare two circularity observers with the published Case 2 time series."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.compare_hysing_terminal_observer import controls
from scripts.verify_hysing_featflow import SOURCE, records


def minimum(t, values):
    i = int(np.argmin(values))
    return dict(time_s=float(t[i]), circularity=float(values[i]))


def measure(root, runs):
    report = []
    for row in runs:
        case, n = row["case"], row["cpd"]
        t = np.asarray(row["time_s"])
        raw = row["raw_contours"]
        if len(raw) != len(t) or t[0] != 0 or t[-1] != 3 or not np.all(np.diff(t) > 0):
            raise ValueError("require a complete three-second trajectory")
        if any(r["open_traces"] or r["circularity"] is None for r in raw):
            raise ValueError("open contours have no closed-bubble circularity")
        prod = np.asarray([r["circularity"] for r in row["observations"]])
        direct = np.asarray([r["circularity"] for r in raw])
        area = np.asarray([r["area_m2"] for r in row["observations"]])
        np.testing.assert_allclose(direct, 2*np.sqrt(np.pi*area)/[r["perimeter_m"] for r in raw],
                                   rtol=1e-12, atol=0)
        terminal = controls(root, case, n)
        groups = {}
        for name, table, _, hashes in records(root, case):
            if row["files_sha256"][name] != hashes:
                raise ValueError("reference data changed")
            start = row["comparison_start_s"]
            times = np.union1d(t[t >= start], table[(table[:, 0] >= start) & (table[:, 0] <= 3), 0])
            times = np.union1d(times, [start, 3.])
            reference = np.interp(times, table[:, 0], table[:, 2])
            result = dict(reference_minimum=minimum(times, reference))
            for label, values, key in (("raw", direct, "raw_half_fraction"), ("production", prod, "production")):
                delta = np.interp(times, t, values) - reference
                left, right = delta[:-1], delta[1:]
                rms = np.sqrt(np.sum(np.diff(times)*(left**2+left*right+right**2)/3)/(3-start))
                result[label] = dict(history_rms=float(rms),
                                     terminal_minus_matched_polygon=float(values[-1]-terminal[name][key]))
            np.testing.assert_allclose(result["production"]["history_rms"], row["errors"][name]["circularity"]["rms"])
            groups[name] = result
        report.append(dict(case=case, cpd=n, accepted_steps=len(t)-1, raw_minimum=minimum(t, direct),
                           production_minimum=minimum(t, prod), raw_terminal=float(direct[-1]),
                           production_terminal=float(prod[-1]), max_raw_gas_loops=max(x["gas_loops"] for x in raw),
                           groups=groups))
    return dict(source=SOURCE, runs=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure(args.reference, json.loads(args.archive.read_text()))
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
