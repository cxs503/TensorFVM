"""Measure terminal Hysing Case 2 contour changes within each external solver."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.verify_hysing_featflow import closed_traces, GROUPS, SOURCE
from scripts.verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
from scripts.verify_hysing_reference_grid import cell_fractions, SKIRT_CUT_M


def compare_levels(root, path):
    raw = path.read_bytes()
    run = json.loads(raw)
    if run["case"] != 2 or run["time_s"][-1] != 3. or run.get("mirrored_half"):
        raise ValueError("expected full-tank terminal case 2 field")
    liquid = torch.tensor(run["terminal_liquid_fraction"], dtype=torch.float64)
    ny, nx = liquid.shape
    h = 1/nx
    if ny != 2*nx or nx != 2*run["cpd"]:
        raise ValueError("inconsistent tank and grid dimensions")
    groups = {}
    for g, (name, levels) in enumerate(zip(GROUPS, [range(4,9), range(1,4), [4]]), 1):
        entries = []
        previous = None
        for level in levels:
            filename = f"c2g{g}l{level}s.txt"
            file = root / filename
            lines = closed_traces(np.loadtxt(file))
            gas = cell_fractions(lines, nx, ny, h, h)
            common = common_with_reference(liquid, h, h, lines)
            metrics = overlap_metrics(1-liquid, gas, common, h, h)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            row = dict(level=level, components=len(lines), sha256=digest)
            specific = {}
            if previous is not None:
                older_lines, older_gas = previous
                union = cell_fractions(older_lines+lines, nx, ny, h, h)
                pair = 2*union-gas-older_gas
                if pair.min().item() < -1e-9:
                    raise ValueError("inconsistent polygon union")
            for region, stop in (("full", ny), ("skirt",round(SKIRT_CUT_M/h))):
                score = metrics[region]["symmetric_difference_m2"]
                specific[region] = dict(gas_cm2=1e4*h*h*float(gas[:stop].sum()),
                                        solver_difference_cm2=1e4*score)
                if previous is not None:
                    step = 1e4*h*h*float(pair[:stop].sum())
                    prev = entries[-1][region]["solver_difference_cm2"]
                    if abs(score*1e4-prev) > step+1e-7:
                        raise ValueError("area distance violates triangle inequality")
                    specific[region]["previous_level_difference_cm2"] = step
                if level == levels[-1]:
                    if digest != run["files_sha256"][name][filename]:
                        raise ValueError("terminal reference digest mismatch")
                    np.testing.assert_allclose(score, run["terminal_shape"][name][region]["symmetric_difference_m2"],
                                               rtol=0., atol=1e-12)
            entries.append(dict(**row, **specific))
            previous = lines, gas
        groups[name] = entries
    return dict(reference_source=SOURCE, history=path.name, history_sha256=hashlib.sha256(raw).hexdigest(),
                cells_per_diameter=run["cpd"], skirt_cut_m=SKIRT_CUT_M, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_levels(args.shapes, args.history), indent=2, allow_nan=False))
