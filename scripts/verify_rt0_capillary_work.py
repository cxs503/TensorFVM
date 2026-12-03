"""Compare consistent RT0 force work with a face-density kick on an initially circular bubble."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.two_phase_vof import balanced_csf_face_forces
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def measure():
    rows = []
    dt = 1e-4
    for case in (1, 2):
        for n in (8, 16, 32):
            s = make_hysing_solver(case, n, "plic", exact_disc=True)
            f = s.alpha.numpy()
            rho = s.props.rho_gas * (1. - f) + s.props.rho_liquid * f
            mx = (rho[:, 1:] + rho[:, :-1]) / 2.
            my = (rho[1:] + rho[:-1]) / 2.
            # The cell average of the physical pressure excess is sigma/R
            # times the gas area fraction, for a 2D circle and zero gravity.
            jump = s.props.sigma / .25
            p = jump * (1. - f)
            exact = p - p.mean()
            for curvature in ("exact", "height_parabola"):
                if curvature == "exact":
                    fu, fv = np.diff(p, axis=1) / s.dx, np.diff(p, axis=0) / s.dy
                else:
                    fx, fy = balanced_csf_face_forces(s.alpha, s.props.sigma, s.dx, s.dy,
                                                     curvature=curvature)
                    fu, fv = fx.numpy(), fy.numpy()
                for refinement in (1, 2):
                    for application in ("velocity_kick", "face_work"):
                        u, v = np.zeros_like(s.u.numpy()), np.zeros_like(s.v.numpy())
                        load = None
                        if application == "velocity_kick":
                            u[:, 1:-1] = dt * fu / mx
                            v[1:-1] = dt * fv / my
                        else:
                            load = (fu, fv)
                        r = project_rt0_velocity(u, v, dt, s.dx, f,
                                                 (s.props.rho_gas, s.props.rho_liquid),
                                                 refinement=refinement, face_force_density=load)
                        speed = max(abs(r.u).max(), abs(r.v).max())
                        gas, liquid = f == 0., f == 1.
                        rows.append(dict(case=case, cells_per_diameter=n, dt_s=dt, sigma_N_m=s.props.sigma,
                                         radius_m=.25, curvature=curvature, refinement=refinement,
                                         application=application, reference_jump_Pa=jump,
                                         pure_phase_jump_Pa=float(r.pressure[gas].mean()-r.pressure[liquid].mean()),
                                         max_speed_m_s=float(speed),
                                         pressure_rms_Pa=float(np.sqrt(np.mean((r.pressure-exact)**2))),
                                         max_divergence_per_s=float(abs(np.diff(r.u, axis=1)+np.diff(r.v,axis=0)).max()/s.dx)))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    rows = measure()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
