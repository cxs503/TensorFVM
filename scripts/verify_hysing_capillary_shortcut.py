"""Compare full and capillary-limited stress-bound iteration on paired Hysing trajectories."""
import argparse
import json
from unittest.mock import patch
from pathlib import Path

import torch

from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def measure(case, cells):
    settings = dict(formulation="rt0_capillary", canonical_material_units=True,
                    viscous_bound_iterations=4, face_curvature="height_circular_resolved_extension")
    solver, control = [make_hysing_rt0_solver(case, cells, **settings) for _ in range(2)]
    # stable_time_step copies the solver and installs its clock's physical
    # coefficients. Bind the reference operator to that copy for each call.
    solver_type = type(solver)
    full_rate = solver_type._stress_viscous_rate
    steps = 0
    saved = 0

    def counted_rate(clock, *, sufficient=None):
        nonlocal saved
        calls = 0

        def counted(bound):
            nonlocal calls
            calls += 1
            return sufficient(bound)

        result = full_rate(clock, sufficient=counted if sufficient else None)
        if calls:
            saved += max(0, 5 - calls)
        return result

    fields = ('alpha', 'u', 'v', 'p')
    while solver.time < 3.:
        with patch.object(solver_type, '_stress_viscous_rate', counted_rate):
            dt = solver.stable_time_step()
        with patch.object(solver_type, '_stress_viscous_rate', lambda clock, **kwargs: full_rate(clock)):
            baseline = control.stable_time_step()
        if dt != baseline:
            raise ArithmeticError(f"time steps differ at {solver.time}")
        dt = min(dt, 3. - solver.time)
        solver.step(dt)
        control.step(dt)
        for name in fields:
            if not torch.equal(getattr(solver, name), getattr(control, name)):
                raise ArithmeticError(f"{name} differs at {solver.time}")
        steps += 1
    return dict(case=case, cells_per_diameter=cells, duration_s=solver.time, steps=steps,
                full_rescalings=4*steps, saved_rescalings=saved,
                maximum_step_difference_s=0., maximum_field_differences=dict.fromkeys(fields, 0.))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, choices=(1, 2), required=True)
    parser.add_argument('--cells', type=int, required=True)
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    row = measure(args.case, args.cells)
    if args.check_against:
        expected, = (r for r in json.loads(args.check_against.read_bytes())
                     if (r['case'], r['cells_per_diameter']) == (args.case, args.cells))
        if row != expected:
            raise ValueError("archived trajectory differs")
    print(json.dumps(row, indent=2, allow_nan=False))
