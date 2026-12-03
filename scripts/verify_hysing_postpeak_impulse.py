"""Compare post-peak Hysing Case 1 impulse budgets with the original speed histories."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_hysing_featflow import records, SOURCE
from scripts.verify_hysing_force_balance import integrate
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver

HISTORY = Path(__file__).resolve().parents[1] / (
    "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_three_grid_plic_pressure_histories.json"
)


def measure(directory, resolutions):
    start, end = .95, 1.5
    archived = json.loads(HISTORY.read_text())
    references, hashes = {}, {}
    for group, table, _, digest in records(directory, 1):
        a, b = np.interp([start, end], table[:,0], table[:,4])
        references[group] = float(b-a)
        hashes[group] = digest
    rows = []
    for n in resolutions:
        for width in (None, 1.):
            history, = [r for r in archived if r["cpd"] == n and r["pressure_link_width"] == width]
            if history["files_sha256"] != hashes:
                raise ValueError("reference files differ from the archived integration")
            solver = make_hysing_solver(1,n,"plic", exact_disc=True, material_momentum=True,
                                        curvature="height_parabola", harmonic_vertex=True,
                                        conservative_stress=True, pressure_link_width=width)
            budget = integrate(solver, start, end)
            a,b = np.interp([start,end], history["time_s"],
                            [v["rise_velocity_m_s"] for v in history["observations"]])
            if not math.isclose(budget["measured_change_m_s"], b-a, abs_tol=1e-11, rel_tol=1e-9):
                raise ValueError("force replay differs from the independently archived trajectory")
            if abs(budget["closure_m_s"]) > 1e-8:
                raise ValueError("projected impulses do not recover the accepted change of rise speed")
            rows.append(dict(cells_per_diameter=n, pressure_link_width=width, budget=budget,
                             speed_change_minus_reference_m_s={
                                 g:budget["measured_change_m_s"]-x for g,x in references.items()}))
    return dict(case=1, interval_s=[start,end], reference_speed_changes_m_s=references,
                files_sha256=hashes, source=SOURCE, runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("references",type=Path)
    p.add_argument("--cpd",type=int,nargs="+",choices=(8,16,32),default=[8,16,32])
    p.add_argument("--check-against",type=Path)
    args = p.parse_args()
    result = measure(args.references,args.cpd)
    if args.check_against:
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
