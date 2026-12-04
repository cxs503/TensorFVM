"""Decompose three-reference Hysing trajectory errors on the union of native time knots."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records, SOURCE


def mean_square(t, signal):
    """Exact interval average of the square of a piecewise-linear signal."""
    a, b = signal[:-1], signal[1:]
    return float(np.sum(np.diff(t) * (a*a + a*b + b*b)) / (3. * (t[-1]-t[0])))


def decompose(t, actual, references):
    centre = np.mean(references, axis=0)
    excess = mean_square(t, actual-centre)
    floor = np.mean([mean_square(t, r-centre) for r in references])
    pooled = np.mean([mean_square(t, actual-r) for r in references])
    pair_floor = sum(mean_square(t, a-b) for a,b in combinations(references, 2)) / len(references)**2
    if not (math.isclose(floor, pair_floor, rel_tol=1e-11, abs_tol=1e-24)
            and math.isclose(pooled, floor+excess, rel_tol=1e-11, abs_tol=1e-24)):
        raise ValueError("squared-error decomposition failed")
    return dict(pooled_rms=math.sqrt(pooled), reference_rms_floor=math.sqrt(floor),
                solver_to_mean_rms=math.sqrt(excess))


def measure(directory, histories, *, split_at=()):
    result = []
    refs_by_case = {}
    for h in histories:
        case = h["case"]
        if case not in refs_by_case:
            refs_by_case[case] = list(records(directory, case))
        refs = refs_by_case[case]
        times = np.array(h["time_s"])
        start, end = h["comparison_start_s"], times[-1]
        if not times[0] <= start < end or not np.all(np.diff(times) > 0):
            raise ValueError("invalid solver clock")
        edges = np.asarray([start, *split_at, end])
        if not np.all(np.diff(edges) > 0.):
            raise ValueError("partition times must increase strictly inside the comparison interval")
        windows = [dict(interval_s=[float(lo), float(hi)], fields={}) for lo, hi in zip(edges, edges[1:])]
        knots = [edges, times[(start < times) & (times < end)]]
        for group, table, _, hashes in refs:
            if not table[0,0] <= start < end <= table[-1,0] or hashes != h["files_sha256"][group]:
                raise ValueError("reference interval or file hashes differ from the archived trajectory")
            knots.append(table[(start < table[:,0]) & (table[:,0] < end),0])
        t = np.unique(np.concatenate(knots))
        fields = {}
        for col, field in [(2, "circularity"), (3, "centroid_y_m"), (4, "rise_velocity_m_s")]:
            actual = np.interp(t, times, [r[field] for r in h["observations"]])
            signals = [np.interp(t, table[:,0], table[:,col]) for _,table,_,_ in refs]
            fields[field] = decompose(t, actual, signals)
            if len(edges) > 2:
                for window in windows:
                    lo, hi = window["interval_s"]
                    indices = slice(t.searchsorted(lo), t.searchsorted(hi)+1)
                    window["fields"][field] = decompose(t[indices], actual[indices],
                                                        [r[indices] for r in signals])
                for key, rms in fields[field].items():
                    integral = sum((w["interval_s"][1]-w["interval_s"][0])*w["fields"][field][key]**2
                                   for w in windows)
                    if not math.isclose(integral/(end-start), rms**2, rel_tol=1e-10, abs_tol=1e-24):
                        raise ArithmeticError("window error energies do not recover the full-interval value")
            original = np.mean([h["errors"][group][field]["rms"]**2 for group,_,_,_ in refs])
            if not math.isclose(fields[field]["pooled_rms"], math.sqrt(original), rel_tol=1e-10):
                raise ValueError("independent per-group integration disagrees")
        result.append(dict(case=case, cells_per_diameter=h["cpd"], mirrored_half=h.get("mirrored_half",False),
                           curvature=h.get("curvature","height_parabola"), pressure_link_width=h["pressure_link_width"],
                           interval_s=[start,float(end)], fields=fields,
                           **({"windows": windows, "transport_reconstruction": h.get("transport_reconstruction", "youngs")}
                              if len(edges)>2 else {})))
    return dict(source=SOURCE, runs=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("references", type=Path)
    p.add_argument("histories", nargs="+", type=Path)
    p.add_argument("--check-against", type=Path)
    p.add_argument("--split-at", type=float, nargs="+", default=(), help="interior physical times in seconds")
    args = p.parse_args()
    rows = []
    for path in args.histories:
        data = json.loads(path.read_text())
        rows.extend(data if isinstance(data, list) else [data])
    result = measure(args.references, rows, split_at=args.split_at)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
