"""Check the first CSF acceleration against a separately assembled sealed-domain projection."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.two_phase_vof import balanced_csf_face_forces
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_verification.geometry import circle_alpha


def gradient_matrix(ny, nx, dx, dy):
    cells = np.arange(ny*nx).reshape(ny, nx)
    minus = np.r_[cells[:, :-1].ravel(), cells[:-1].ravel()]
    plus = np.r_[cells[:, 1:].ravel(), cells[1:].ravel()]
    h = np.repeat([dx, dy], [ny*(nx-1), (ny-1)*nx])
    ids = np.arange(len(h))
    return sparse.coo_matrix((np.r_[-1/h, 1/h], (np.r_[ids, ids], np.r_[minus, plus])),
                             shape=(len(ids), cells.size)).tocsr()


def measure():
    dt = .000125
    rows = []
    for cells in (8, 16, 32):
        for method in ('height_parabola', 'height_circular'):
            solver = make_hysing_solver(2, cells, 'plic', exact_disc=True, material_momentum=True,
                                        conservative_stress=True, harmonic_vertex=True, curvature=method,
                                        mixed_cell_weighting=True)
            solver.tp.gravity = 0.
            nx, ny = 2*cells, 4*cells
            dx, dy = solver.dx, solver.dy
            alpha = 1-circle_alpha(nx, ny, 1., 2., (.5+dx/4, .5+3*dy/8), .25)
            solver.set_alpha(alpha)
            grad = gradient_matrix(ny, nx, dx, dy)
            rho = 1.+999.*alpha.numpy()
            density = np.r_[((rho[:, :-1]+rho[:, 1:])/2).ravel(), ((rho[:-1]+rho[1:])/2).ravel()]
            fx, fy = balanced_csf_face_forces(alpha, 1.96, dx, dy, curvature=method, mixed_cell_weighting=True)
            # Subtract the exact, integrable Young–Laplace pressure force.
            force_error = np.r_[fx.numpy().ravel(), fy.numpy().ravel()]+7.84*(grad@alpha.numpy().ravel())
            acceleration = force_error/density
            # Remove the constant pressure nullspace by fixing one cell to zero.
            reduced = grad[:, 1:]
            matrix = reduced.T @ sparse.diags(1/density) @ reduced
            pressure = spsolve(matrix.tocsc(), reduced.T@acceleration)
            potential = (reduced@pressure)/density
            solenoidal = acceleration-potential
            def norm(a):
                return np.sqrt(np.dot(density*a, a)/density.sum())
            if abs(norm(acceleration)**2-norm(potential)**2-norm(solenoidal)**2)>1e-11*max(1.,norm(acceleration)**2):
                raise ArithmeticError("weighted projection energy balance failed")
            solver.step(dt)
            velocity = np.r_[solver.u[:, 1:-1].numpy().ravel(), solver.v[1:-1].numpy().ravel()]
            difference = np.max(np.abs(velocity-dt*solenoidal))
            if difference > 2e-10:
                raise ArithmeticError(f"first-step solver velocity differs from direct projection by {difference}")
            rows.append(dict(cells=cells, method=method, weighted_error_rms_m_s2=norm(acceleration),
                             weighted_gradient_rms_m_s2=norm(potential), weighted_solenoidal_rms_m_s2=norm(solenoidal),
                             predicted_peak_m_s=float(dt*np.max(np.abs(solenoidal))),
                             measured_peak_m_s=float(np.max(np.abs(velocity))),
                             max_component_difference_m_s=float(difference)))
    return dict(dt_s=dt, offset_cells=[.25,.375], reference_jump_pa=7.84, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
