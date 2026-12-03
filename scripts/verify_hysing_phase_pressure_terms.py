"""Resolve the pressure response to an incoming Hysing liquid-fraction substitution."""
import argparse
import itertools
import json
import math
from pathlib import Path

import torch
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.two_phase_solver import TwoPhaseSolver
if __package__:
    from .verify_hysing_unit_replay import TracedProjection
    from .check_hysing_centroid_feedback import compare
else:
    from verify_hysing_unit_replay import TracedProjection
    from check_hysing_centroid_feedback import compare


TERMS = ("material_transport", "capillary_velocity_increment", "remaining_predictor", "density_operator")


def increments(solver, dt):
    rho = solver.rho_field
    inv = (2./(rho[:,1:]+rho[:,:-1]), 2./(rho[1:]+rho[:-1]))
    terms = []
    for axis, interior in enumerate(((slice(None), slice(1,-1)), (slice(1,-1), slice(None)))):
        predictor = solver.predictor[axis]
        advective = torch.zeros_like(predictor)
        capillary = torch.zeros_like(predictor)
        advective[interior] = solver.transport[axis]
        capillary[interior] = dt*solver.capillary[axis]*inv[axis]
        terms.append((advective, capillary))
    return terms


def record(native, replaced, initial_p, dt, step):
    terms_a = increments(native, dt)
    terms_b = increments(replaced, dt)
    difference = native.p-replaced.p
    row, col = divmod(difference.abs().argmax().item(), difference.shape[1])
    values = []
    for mask in range(16):
        predictor = []
        for axis, (a,b) in enumerate(zip(terms_a,terms_b)):
            base = native.predictor[axis]
            change = replaced.predictor[axis]-base
            transport, capillary = (b[i]-a[i] for i in range(2))
            other = change-transport-capillary
            if mask & 7 == 7:
                partial = replaced.predictor[axis]
            else:
                partial = base.clone()
                for index, delta in enumerate((transport,capillary,other)):
                    if mask & (1 << index):
                        partial += delta
            predictor.append(partial)
        operator = replaced if mask & 8 else native
        dp = TwoPhaseSolver._projection_pressure(operator, *predictor, dt)
        if not operator.cg_diagnostics["converged"]:
            raise AssertionError("hybrid pressure solve failed to converge")
        values.append((initial_p[row,col]+dp[row,col]).item())
    if values[0] != native.p[row,col].item() or values[-1] != replaced.p[row,col].item():
        raise AssertionError("reconstructed endpoint pressure differs from actual step")
    contributions = dict.fromkeys(TERMS, 0.)
    for order in itertools.permutations(range(4)):
        mask = 0
        for index in order:
            target = mask | (1 << index)
            contributions[TERMS[index]] += (values[mask]-values[target])/24
            mask = target
    residual = sum(contributions.values()) - difference[row,col].item()
    if abs(residual) > 1.e-13:
        raise AssertionError("pressure allocations did not close")
    return dict(step=step,time_s=native.time,dt_s=dt,row=row,column=col,
                x_m=(col+.5)*native.dx,y_m=(row+.5)*native.dy,
                native_minus_substituted_Pa=difference[row,col].item(),corner_pressures_Pa=values,
                signed_contributions_Pa=contributions,closure_Pa=residual)


def run():
    def solver(scaled):
        return make_hysing_solver(1,16,"plic",bubble_units=scaled,solver_type=TracedProjection,
                                  conservative_stress=True,harmonic_vertex=True,curvature="height_parabola",
                                  material_momentum=True,exact_disc=True)
    si, converted, arm = solver(False), solver(True), solver(False)
    clock = .5/math.sqrt(.5*si.tp.gravity)
    rows = []
    step = 0
    while si.time < .5:
        step += 1
        dt = min(si.stable_time_step(), .5-si.time)
        if step in (47,56,58,61):
            arm.set_alpha(converted.alpha.clone())
            arm.u, arm.v, arm.p = si.u.clone(), si.v.clone(), si.p.clone()
            initial_p = si.p.clone()
            arm.time, arm._plic_sweeps = si.time, si._plic_sweeps
            arm.step(dt)
        converted.step(dt/clock)
        si.step(dt)
        if step in (47,56,58,61):
            rows.append(record(si, arm, initial_p, dt, step))
    return dict(case=1,cpd=16,terms=list(TERMS),steps=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = run()
    if args.check_against:
        compare(result, json.loads(args.check_against.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
