"""Compute the sharp three-reference lower bound for each Hysing projection."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions
from scripts.verify_hysing_projected_distance import projected_distance


def reference_floor(profiles, spacing):
    if len(profiles) != 3:
        raise ValueError("expected three reference distributions")
    pairs = {
        f"{a}/{b}": projected_distance(profiles[a], profiles[b], spacing)["distance_m"]
        for a, b in combinations(profiles, 2)
    }
    # At each mass quantile the median minimizes the sum of three distances.
    # Twice that minimum is the sum of all three pairwise distances.
    return pairs, sum(pairs.values()) / 6


def measure(directory, archive):
    previous = json.loads(archive.read_bytes())
    references = list(records(directory, 2))
    if previous["reference_sha256"] != {g: h for g, _, _, h in references}:
        raise ValueError("external reference digest changed")
    rows = []
    for row in previous["rows"]:
        n = row["cells_per_diameter"]
        h = .5 / n
        fields = {g: cell_fractions(traces, 2*n, 4*n, h, h).numpy()
                  for g, _, traces, _ in references}
        budgets = {}
        for axis, direction in enumerate(("x", "y")):
            profiles = {g: field.sum(axis) for g, field in fields.items()}
            pairs, floor = reference_floor(profiles, h)
            observed = float(np.mean([row["groups"][g][direction]["distance_m"] for g in fields]))
            if observed < floor - 1e-13:
                raise ArithmeticError("mean distance falls below the reference optimum")
            budgets[direction] = dict(pair_distances_m=pairs, minimum_mean_distance_m=floor,
                                      solver_mean_distance_m=observed, excess_m=observed-floor)
        rows.append(dict(cells_per_diameter=n, axes=budgets))
    return dict(source=SOURCE, time_s=previous["time_s"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("distances", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.reference, args.distances), indent=2, allow_nan=False))
