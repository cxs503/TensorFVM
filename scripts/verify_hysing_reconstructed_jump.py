"""Compare face work and weak interfacial traction with a native height-parabola curvature estimate."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.verify_hysing_moving_pressure import ImplicitStressWorkTrial
from scripts.verify_hysing_pressure_link_history import run
from tensorfvm.rt0_pressure import project_rt0_velocity
from tensorfvm.two_phase_curvature import adaptive_height_curvature
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def vertex_jump(alpha, spacing, sigma):
    """Average cell curvature at each vertex, weighting cuts by liquid/gas coexistence."""
    curvature = adaptive_height_curvature(alpha, spacing, spacing, smoothing=3,
                                           facet_fallback=True, parabola_fallback=True).numpy()
    a = alpha.numpy()
    weights = a * (1.-a)
    # At a grid-aligned material face both incident cells can be pure.
    # Use the arithmetic curvature there so aligned interfaces still exert traction.
    weights = np.pad(weights, 1, mode="edge")
    curvature = np.pad(curvature, 1, mode="edge")
    def adjacent_sum(values):
        return values[:-1,:-1] + values[:-1,1:] + values[1:,:-1] + values[1:,1:]
    total = adjacent_sum(weights)
    value = .25 * adjacent_sum(curvature)
    np.divide(adjacent_sum(weights*curvature), total, out=value, where=total>0.)
    return sigma * value


class ReconstructedJumpTrial(ImplicitStressWorkTrial):
    def _csf_face_forces(self):
        self.jump = vertex_jump(self.alpha, self.dx, self.props.sigma) if self.props.surface_tension else None
        return None, None

    def _project_rt0(self, u, v, dt, spacing, fraction, densities, *, order):
        # Cancel the uniform predictor kick and integrate gravity in the RT0 mass.
        tentative = v.copy()
        tentative[1:-1] += dt * self.tp.gravity
        return project_rt0_velocity(u, tentative, dt, spacing, fraction, densities,
                                    body_acceleration=(0., -self.tp.gravity),
                                    interface_pressure_jump=self.jump, refinement=self.refinement,
                                    dynamic_viscosities=self._rt0_viscosities)


def static():
    rows=[]
    for case in (1,2):
        for n in (8,16,32,64):
            s = make_hysing_solver(case,n,"plic",exact_disc=True)
            a, sigma = s.alpha.numpy(), s.props.sigma
            q = vertex_jump(s.alpha,s.dx,sigma)
            p = (1.-a)*sigma/.25
            for refinement in (1,2):
                result = project_rt0_velocity(np.zeros_like(s.u.numpy()),np.zeros_like(s.v.numpy()),
                                              1e-4,s.dx,a,(s.props.rho_gas,s.props.rho_liquid),
                                              refinement=refinement,interface_pressure_jump=q)
                rows.append(dict(case=case,cpd=n,refinement=refinement,reference_jump_Pa=sigma/.25,
                                 measured_jump_Pa=float(result.pressure[a==0.].mean()-result.pressure[a==1.].mean()),
                                 pressure_rms_error_Pa=float(np.sqrt(np.mean((result.pressure-(p-p.mean()))**2))),
                                 max_speed_m_s=float(max(abs(result.u).max(),abs(result.v).max()))))
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--cells",type=int,choices=(8,16,24,32))
    parser.add_argument("--pressure-refinement",type=int,choices=(1,2),default=1)
    parser.add_argument("--check-against",type=Path)
    args=parser.parse_args()
    if bool(args.reference) != bool(args.cells):
        parser.error("supply the reference directory and cells together for a moving run")
    if not args.reference and args.pressure_refinement != 1:
        parser.error("the static sweep already includes both refinements")
    if args.reference:
        model = "rt0_stokes_interface_jump" if args.pressure_refinement==1 else "rt0_subcells2_stokes_interface_jump"
        result=dict(model=model,**run(args.reference,2,args.cells,None,3.,
                    terminal_shape=True, solver_type=partial(ReconstructedJumpTrial, refinement=args.pressure_refinement)))
    else:
        result=static()
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(result,json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
