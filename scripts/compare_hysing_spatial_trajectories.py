"""Measure successive-grid differences over the common physical time window."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors
else:
    from verify_hysing_featflow import HISTORY_FIELDS, integrated_history_errors


def compare(archive):
    start, end = archive["start_s"], archive["end_s"]
    grids = sorted((int(cpd), grid) for cpd, grid in archive["grids"].items())
    if len(grids) < 2 or start >= end:
        raise ValueError("need at least two grids and a positive common time interval")
    comparisons = []
    for (nc, coarse), (nf, fine) in zip(grids, grids[1:]):
        result = {}
        if set(coarse["methods"]) != set(fine["methods"]):
            raise ValueError("grids must report matching transport methods")
        for name in coarse["methods"]:
            tables = []
            for grid in (coarse, fine):
                table = np.array([[row["time_s"], *(row["bubble"][name][key] for key in HISTORY_FIELDS)]
                                  for row in grid["bracketing_samples"]])
                if (not np.isfinite(table).all() or not np.all(np.diff(table[:,0]) > 0)
                        or table[0,0] > start or table[-1,0] < end):
                    raise ValueError("finite strictly increasing samples must bracket the requested interval")
                tables.append(table)
            a, b = tables
            times = np.r_[start, a[(a[:,0]>start) & (a[:,0]<end),0], end]
            interpolated = [np.interp(times, a[:,0], col) for col in a[:,1:].T]
            observations = [dict(zip(HISTORY_FIELDS, row)) for row in zip(*interpolated)]
            result[name] = integrated_history_errors(times, observations, {"fine": b})["fine"]
        comparisons.append(dict(coarse_cells_per_diameter=nc, fine_cells_per_diameter=nf, methods=result))
    return dict(start_s=start, end_s=end, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.archive.read_text())), indent=2, allow_nan=False))
