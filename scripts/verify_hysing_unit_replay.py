"""Trace half-second Case 1 unit errors with continuous and common-state steps."""
import argparse
import json
import math
from pathlib import Path

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


class TracedProjection(TwoPhaseSolver):
    def _csf_face_forces(self):
        forces = super()._csf_face_forces()
        self.capillary = forces
        return forces

    def _plic_momentum_increment(self, u, v, dt, rho_u, rho_v):
        increment = super()._plic_momentum_increment(u, v, dt, rho_u, rho_v)
        self.transport = increment
        return increment

    def _projection_pressure(self, u_star, v_star, dt):
        self.predictor = (u_star, v_star)
        return super()._projection_pressure(u_star, v_star, dt)


def reset_from_si(target, si, speed, pressure, clock):
    target.set_alpha(si.alpha.clone())
    target.u, target.v = si.u/speed, si.v/speed
    target.p = si.p/pressure
    target.time = si.time/clock
    if target.tp.warm_start_pressure:
        raise ValueError("replay assumes a cold-start pressure solver")


def fields(solver):
    return dict(alpha=(solver.alpha,), capillary_N_m3=solver.capillary,
                momentum_increment_m_s=solver.transport, predictor_m_s=solver.predictor,
                corrected_m_s=(solver.u, solver.v), pressure_Pa=(solver.p,))


def discrepancy(si, other, scales):
    measured = fields(other)
    result = {}
    for name, values in fields(si).items():
        scale = scales[name]
        result[name] = max((x-scale*y).abs().max().item() for x, y in zip(values, measured[name]))
    return result


def run(cpd, width):
    def solver(scaled):
        return make_hysing_solver(1, cpd, "plic", solver_type=TracedProjection, bubble_units=scaled,
                                  pressure_link_width=width, conservative_stress=True, harmonic_vertex=True,
                                  curvature="height_parabola", material_momentum=True, exact_disc=True)
    si, continuous, common, control = (solver(flag) for flag in (False, True, True, False))
    diameter = .5
    speed = math.sqrt(diameter*si.tp.gravity)
    pressure = si.tp.rho_liquid*speed**2
    clock = diameter/speed
    scales = dict(alpha=1., capillary_N_m3=pressure/diameter, momentum_increment_m_s=speed,
                  predictor_m_s=speed, corrected_m_s=speed, pressure_Pa=pressure)
    rows = []
    while si.time < .5:
        stable = si.stable_time_step()
        if not math.isclose(continuous.stable_time_step()*clock, stable, rel_tol=1e-7):
            raise ValueError("time steps no longer match")
        dt = min(stable, .5-si.time)
        reset_from_si(common, si, speed, pressure, clock)
        reset_from_si(control, si, 1., 1., 1.)
        for instance,step in ((si,dt), (continuous,dt/clock), (common,dt/clock), (control,dt)):
            instance.step(step)
        identical = discrepancy(si, control, dict.fromkeys(scales,1.))
        if any(identical.values()):
            raise ValueError(f"SI reset changed the step: {identical}")
        rows.append(dict(step=len(rows)+1,time_s=si.time,dt_s=dt,continuous=discrepancy(si,continuous,scales),
                         common_state=discrepancy(si,common,scales)))
    return dict(case=1,cpd=cpd,pressure_link_width=width,rows=rows,si_control_max_difference=0.)


if __name__ == "__main__":
    from check_hysing_centroid_feedback import compare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, choices=(8,16), required=True)
    parser.add_argument("--pressure-link-width", type=float)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = run(args.cpd, args.pressure_link_width)
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
