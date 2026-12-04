"""Resolve terminal Hysing volume-fraction error by reflection about the tank centre."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.verify_hysing_featflow import SOURCE, records
from scripts.verify_hysing_reference_grid import cell_fractions


def error_budget(gas, reference, spacing):
    """Integrate squared fraction errors, weighting all cells by their area."""
    if gas.shape != reference.shape or gas.ndim != 2 or not spacing > 0:
        raise ValueError("expected matching tank fields and positive cell size")

    def squared(field):
        return float(np.sum(field**2) * spacing**2)

    error = gas - reference
    even = (error + error[:, ::-1]) / 2
    odd = (error - error[:, ::-1]) / 2
    symmetric_gas = (gas + gas[:, ::-1]) / 2
    total = squared(error)
    np.testing.assert_allclose(squared(even) + squared(odd), total, atol=1e-18, rtol=1e-13)
    return dict(total_m2=total, even_m2=squared(even), odd_m2=squared(odd),
                solver_odd_m2=squared(gas-symmetric_gas),
                reference_odd_m2=squared((reference-reference[:, ::-1])/2),
                symmetrized_solver_error_m2=squared(symmetric_gas-reference))


def measure(directory, paths):
    refs = list(records(directory, 2))
    rows = []
    for path in paths:
        raw = path.read_bytes()
        history = json.loads(raw)
        n = history["cpd"]
        gas = 1 - np.asarray(history["terminal_liquid_fraction"])
        if (history["case"] != 2 or history["time_s"][-1] != 3.
                or not history.get("complementary_split_flux") or gas.shape != (4*n, 2*n)):
            raise ValueError("expected the complete complementary-flux Case 2 terminal field")
        h = .5 / n
        groups = {}
        for group, _, traces, hashes in refs:
            if history["files_sha256"][group] != hashes:
                raise ValueError("reference digest differs from the archived trajectory")
            target = cell_fractions(traces, 2*n, 4*n, h, h).numpy()
            budget = error_budget(gas, target, h)
            np.testing.assert_allclose(budget["symmetrized_solver_error_m2"],
                                       budget["even_m2"] + budget["reference_odd_m2"],
                                       atol=1e-18, rtol=1e-13)
            groups[group] = budget
        rows.append(dict(cells_per_diameter=n, history=path.name,
                         sha256=hashlib.sha256(raw).hexdigest(), groups=groups))
    return dict(time_s=3., reflection_x_m=.5, reference_source=SOURCE,
                reference_sha256={name:hashes for name,_,_,hashes in refs}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("histories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(measure(args.reference, args.histories), indent=2, allow_nan=False))
