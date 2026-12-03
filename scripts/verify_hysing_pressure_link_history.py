"""Measure a complete Hysing trajectory with arithmetic or finite-width pressure density."""
import argparse
import json

from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
if __package__:
    from .verify_hysing_featflow import SOURCE, integrated_history_errors, records
else:
    from verify_hysing_featflow import SOURCE, integrated_history_errors, records


def run(directory, case, n, width, end):
    solver = make_hysing_solver(case, n, "plic", exact_disc=True, material_momentum=True,
                                conservative_stress=True, harmonic_vertex=True,
                                curvature="height_parabola", pressure_link_width=width)
    times, observations = [], []
    while True:
        metrics = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v)
        times.append(solver.time)
        observations.append(dict(area_m2=metrics["volume"], centroid_y_m=metrics["yc"],
                                 circularity=metrics["circularity"], rise_velocity_m_s=metrics["rise_velocity"]))
        if solver.time >= end:
            break
        solver.step(min(solver.stable_time_step(), end-solver.time))
    tables, digests = {}, {}
    for group, table, _, hashes in records(directory, case):
        tables[group] = table
        digests[group] = hashes
    # All three groups cover 0.01 s. Include that instant explicitly in
    # the numerical trajectory before comparing on the union of time knots.
    start = .01
    first = {key: float(np.interp(start, times, [obs[key] for obs in observations]))
             for key in observations[0]}
    index = int(np.searchsorted(times, start, side="right"))
    errors = integrated_history_errors([start, *times[index:]], [first, *observations[index:]], tables)
    return dict(case=case, cpd=n, pressure_link_width=width, time_s=times, observations=observations,
                comparison_start_s=start, errors=errors, source=SOURCE, files_sha256=digests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--case", type=int, choices=(1, 2), required=True)
    p.add_argument("--cpd", type=int, required=True)
    p.add_argument("--pressure-link-width", type=float)
    p.add_argument("--end", type=float, default=1.)
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    if not .01 < a.end <= 3.:
        p.error("require an end time after 0.01 s and at or before 3 s")
    result = run(a.directory, a.case, a.cpd, a.pressure_link_width, a.end)
    if a.check_against:
        from check_hysing_centroid_feedback import compare
        archived = json.loads(a.check_against.read_text())
        row, = [r for r in archived if (r["case"], r["cpd"], r["pressure_link_width"]) ==
                (a.case, a.cpd, a.pressure_link_width)]
        compare(result, row)
    print(json.dumps(result, indent=2, allow_nan=False))
