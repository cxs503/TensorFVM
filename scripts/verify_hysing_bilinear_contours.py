"""Integrate the same terminal Hysing MAC field on simulated and independent outlines."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.vof_plic import cut_centered_moments, linear_half_face_velocities, reconstruct

if __package__:
    from .check_hysing_centroid_feedback import ARCHIVE, compare
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_native_moment_flux import terminal_solver
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from check_hysing_centroid_feedback import ARCHIVE, compare
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_native_moment_flux import terminal_solver
    from verify_hysing_reference_grid import polygon_cell_moments


def measure(directory, solver):
    _, endpoints = linear_half_face_velocities(solver.u, solver.v, endpoints=True)

    def observe(liquid, first, xy):
        return {key: bubble_metrics(liquid, solver.dx, solver.dy, vertical_face_velocity=endpoints,
                                    centered_gas_moments=first, centered_gas_xy_moment=cross,
                                    compute_circularity=False)["rise_velocity"]
                for key, cross in (("affine", None), ("bilinear", xy))}

    normal, _ = reconstruct(solver.alpha, plane_tolerance=0.)
    first, xy = cut_centered_moments(solver.alpha, normal, include_xy=True)
    simulated = observe(solver.alpha, -first, -xy)
    groups = {}
    for name, table, traces, hashes in records(directory, 2):
        gas, first, xy = polygon_cell_moments(traces, solver.nx, solver.ny, solver.dx, solver.dy, include_xy=True)
        native = observe(1.-gas, first, xy)
        if not table[0, 0] <= solver.time <= table[-1, 0]:
            raise ValueError("terminal observation is outside published trajectory")
        published = float(np.interp(solver.time, table[:, 0], table[:, 4]))
        groups[name] = dict(files_sha256=hashes, reference_rise_m_s=published, native_contour_m_s=native,
                            simulated_error_m_s=simulated["bilinear"]-published,
                            native_contour_error_m_s=native["bilinear"]-published)
    return dict(cpd=solver.nx//2, time_s=solver.time, source=SOURCE, simulated_m_s=simulated, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cpd", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    result = measure(args.directory, terminal_solver(args.cpd))
    if args.check_archive:
        archive = json.loads(ARCHIVE.with_name("bilinear_terminal_contours.json").read_text())
        compare(result, next(row for row in archive if row["cpd"] == args.cpd))
    print(json.dumps(result, indent=2, allow_nan=False))
