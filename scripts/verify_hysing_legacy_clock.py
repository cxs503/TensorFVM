"""Compare the archived legacy observation windows with the original SI tables."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.verify_hysing_featflow import SOURCE, records
from tensorfvm.twophase_gap.hysing_gate import HysingCase, compute_terminal_velocity
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure(directory):
    base = Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
    diameter, speed = .5, math.sqrt(.5 * .98)
    clock = diameter / speed
    n = 16
    archive = json.loads((base / f"leg_hysing_{n}.json").read_text())
    history, record = archive["history"], archive["record"]
    u = compute_terminal_velocity(history)
    if not math.isclose(u, record["terminal_velocity"], rel_tol=1e-12):
        raise ValueError("legacy speed differs from its archived centroid slope")
    count = max(2, len(history) // 4)
    t0, t1 = history[-count]["time"] * clock, history[-1]["time"] * clock
    groups = []
    materials = {}
    for case in (1, 2):
        tp = make_hysing_solver(case, 4, "plic").tp
        materials[str(case)] = dict(density_ratio=tp.rho_liquid / tp.rho_gas,
                                    viscosity_ratio=tp.mu_liquid / tp.mu_gas,
                                    eotvos=tp.rho_liquid * tp.gravity * diameter**2 / tp.sigma)
        for group, data, _, hashes in records(directory, case):
            if not data[0, 0] <= t0 < t1 <= 3. <= data[-1, 0]:
                raise ValueError("reference does not bracket both clock readings")
            y0, y1 = np.interp([t0, t1], data[:, 0], data[:, 3])
            slope = float((y1-y0) / (t1-t0))
            groups.append(dict(case=case, group=group, files_sha256=hashes,
                               window_mean_centroid_velocity_m_s=slope,
                               velocity_at_window_end_m_s=float(np.interp(t1, data[:,0], data[:,4])),
                               velocity_at_3s_m_s=float(np.interp(3., data[:,0], data[:,4]))))
    entry = dict(cpd=n, samples=len(history), window_samples=count, time_s=[t0,t1],
                     legacy_window_mean_bubble_units=u, legacy_window_mean_m_s=u*speed,
                     published=groups)
    legacy = HysingCase()
    return dict(published_materials=materials, legacy_material=dict(eotvos=record["eotvos"],
                density_ratio=legacy.density_ratio, viscosity_ratio=legacy.viscosity_ratio), source=SOURCE, diameter_m=diameter, velocity_base_m_s=speed, time_base_s=clock, runs=[entry])


if __name__ == "__main__":
    from scripts.check_hysing_centroid_feedback import compare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.references)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
