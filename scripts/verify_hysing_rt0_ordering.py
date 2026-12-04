"""Measure SuperLU factor entries on a frozen Case 2 bubble and verify the pressure projection."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.sparse.linalg import splu, spsolve

from scripts.check_hysing_centroid_feedback import compare
from scripts.verify_rt0_layered_pressure import measure
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def frozen_projection(n):
    solver = make_hysing_solver(2, n, "plic", exact_disc=True)
    args = (np.zeros_like(solver.u), np.zeros_like(solver.v), .001, solver.dx, solver.alpha, (1., 1000.))
    options = dict(refinement=2, body_acceleration=(0., -.98), dynamic_viscosities=(.1, 10.))
    default = project_rt0_velocity(*args, **options)
    with patch("tensorfvm.rt0_pressure.spsolve", wraps=spsolve) as solve:
        ordered = project_rt0_velocity(*args, **options, symmetric_ordering=True)
    matrix, rhs = solve.call_args.args
    assert solve.call_args.kwargs == dict(permc_spec="MMD_AT_PLUS_A", use_umfpack=False)
    factors = {}
    for ordering in ("COLAMD", "MMD_AT_PLUS_A"):
        lu = splu(matrix, permc_spec=ordering)
        residual = matrix @ lu.solve(rhs) - rhs
        factors[ordering] = dict(entries=lu.L.nnz + lu.U.nnz,
                                 relative_residual=float(np.linalg.norm(residual) / np.linalg.norm(rhs)))
    return dict(cells_per_diameter=n, matrix_entries=matrix.nnz, factors=factors,
                pressure_difference_Pa=float(abs(ordered.pressure - default.pressure).max()),
                velocity_difference_m_s=float(max(abs(ordered.u-default.u).max(), abs(ordered.v-default.v).max())),
                divergence_per_s=float(abs(np.diff(ordered.u, axis=1) + np.diff(ordered.v, axis=0)).max()/solver.dx))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    report = dict(scipy=scipy.__version__, frozen_case2=[frozen_projection(n) for n in (8, 16, 24, 32)],
                  layers=measure(2, symmetric_ordering=True))
    if args.check_against:
        compare(report, json.loads(args.check_against.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
