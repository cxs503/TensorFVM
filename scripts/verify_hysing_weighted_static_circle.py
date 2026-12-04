"""Test the resolved and weighted-frame pressure jumps on stationary circles."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_gate import row_adjusted_phase_pressure
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales
from tensorfvm.vof_verification.geometry import circle_alpha


def trajectory(case, cells, units, offset, method, tension=True, *, observe_pressure=None):
    scale = HysingUnitScales(*units)
    solver = make_hysing_rt0_solver(case, cells, unit_scales=scale, formulation="rt0_capillary",
                                    canonical_material_units=True, face_curvature=method)
    solver.tp.gravity = 0.
    solver.props.surface_tension = tension
    spacing = .5 / cells
    centre = (.5 + offset[0]*spacing, .5 + offset[1]*spacing)
    gas = circle_alpha(2*cells, 4*cells, 1., 2., centre, .25)
    solver.set_alpha(1-gas)
    area0 = float(gas.sum())*spacing**2
    if abs(area0-math.pi*.25**2) > 1e-13:
        raise ArithmeticError("circle fractions do not integrate to the analytic area")
    step_s = .000125
    dt = step_s * scale.velocity_m_s / scale.length_m
    peak = 0.
    samples = []
    exact = (98. if case == 1 else 7.84) if tension else 0.
    for step in range(1, 41):
        if dt > solver.stable_time_step():
            raise ArithmeticError("prescribed step exceeds the stability limit")
        solver.step(dt)
        speed = max(solver.u.abs().max().item(), solver.v.abs().max().item())*scale.velocity_m_s
        peak = max(peak, speed)
        if step in (1, 8, 40):
            pressure = solver.p * (scale.density_kg_m3 * scale.velocity_m_s**2)
            if observe_pressure is not None:
                observe_pressure(step, pressure, solver.alpha)
            jump = row_adjusted_phase_pressure(solver.alpha, pressure)
            samples.append(dict(time_s=step*step_s, jump_Pa=jump, signed_error_Pa=jump-exact,
                                speed_m_s=speed, peak_speed_m_s=peak,
                                area_change_m2=float((1-solver.alpha).sum())*spacing**2-area0))
    return dict(case=case,cells=cells,units=units,offset_cells=offset,method=method,
                expected_jump_Pa=exact, samples=samples)


def measure():
    methods = ("height_circular_resolved_extension", "height_circular_weighted_frame_extension")
    rows = [trajectory(case, n, units, offset, method)
            for case in (1,2) for n in (8,16,24)
            for units in ((1.,1.,1.), (.5,.7,1000.))
            for offset in ((0.,0.), (.5,.5)) for method in methods]
    control = trajectory(2,16,(1.,1.,1.),(.5,.5),methods[1],False)
    if any(s["jump_Pa"] or s["peak_speed_m_s"] for s in control["samples"]):
        raise ArithmeticError("stationary zero-tension control moved")
    return dict(runs=rows,zero_tension_control=control)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    args = p.parse_args()
    result = measure()
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
