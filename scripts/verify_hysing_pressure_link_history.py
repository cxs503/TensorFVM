"""Measure a complete Hysing trajectory with arithmetic or finite-width pressure density."""
import argparse
import json

from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
if __package__:
    from .verify_hysing_featflow import SOURCE, integrated_history_errors, records
    from .verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from .verify_hysing_reference_grid import cell_fractions
else:
    from verify_hysing_featflow import SOURCE, integrated_history_errors, records
    from verify_hysing_geometric_overlap import common_with_reference, overlap_metrics
    from verify_hysing_reference_grid import cell_fractions


def run(directory, case, n, width, end, *, terminal_shape=False):
    if terminal_shape and (end != 3. or n % 8):
        raise ValueError("terminal outlines require t = 3 s and a grid aligned with the skirt cut")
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
    shapes = {}
    for group, table, contours, hashes in records(directory, case):
        tables[group] = table
        digests[group] = hashes
        if terminal_shape:
            fraction = cell_fractions(contours, solver.nx, solver.ny, solver.dx, solver.dy)
            common = common_with_reference(solver.alpha, solver.dx, solver.dy, contours)
            shapes[group] = overlap_metrics(1.-solver.alpha, fraction, common, solver.dx, solver.dy)
    # All three groups cover 0.01 s. Include that instant explicitly in
    # the numerical trajectory before comparing on the union of time knots.
    start = .01
    first = {key: float(np.interp(start, times, [obs[key] for obs in observations]))
             for key in observations[0]}
    index = int(np.searchsorted(times, start, side="right"))
    errors = integrated_history_errors([start, *times[index:]], [first, *observations[index:]], tables)
    extras = {"terminal_shape": shapes} if terminal_shape else {}
    return dict(**extras, case=case, cpd=n, pressure_link_width=width, time_s=times, observations=observations,
                comparison_start_s=start, errors=errors, source=SOURCE, files_sha256=digests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--case", type=int, choices=(1, 2), required=True)
    p.add_argument("--cpd", type=int, required=True)
    p.add_argument("--pressure-link-width", type=float)
    p.add_argument("--end", type=float, default=1.)
    p.add_argument("--terminal-shape", action="store_true", help="compare the 3 s PLIC field with all original outlines")
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    if not .01 < a.end <= 3.:
        p.error("require an end time after 0.01 s and at or before 3 s")
    result = run(a.directory, a.case, a.cpd, a.pressure_link_width, a.end, terminal_shape=a.terminal_shape)
    if a.check_against:
        from check_hysing_centroid_feedback import compare
        archived = json.loads(a.check_against.read_text())
        matches = [r for r in archived if (r["case"], r["cpd"], r["pressure_link_width"],
                   r["time_s"][-1], "terminal_shape" in r) ==
                   (a.case, a.cpd, a.pressure_link_width, a.end, a.terminal_shape)]
        if len(matches) != 1:
            p.error("expected one archive row matching case, grid, width, end time and shape option")
        compare(result, matches[0])
    print(json.dumps(result, indent=2, allow_nan=False))
