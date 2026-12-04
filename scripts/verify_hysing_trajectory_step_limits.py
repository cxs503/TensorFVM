"""Resolve the active capillary or advective-viscous bound along physical Hysing trajectories."""
import argparse
import json
import math
from pathlib import Path

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver


def measure(case, cells, iterations):
    solver = make_hysing_rt0_solver(case, cells, formulation="rt0_capillary", canonical_material_units=True,
                                    viscous_bound_iterations=iterations, face_curvature="height_circular_resolved_extension")
    h = .5 / cells
    sigma = {1: 24.5, 2: 1.96}[case]
    capillary_step = .5 * math.sqrt(1000. * h**3 / (2. * math.pi * sigma))
    counts = {"capillary": 0, "advection_viscosity": 0}
    durations = dict.fromkeys(counts, 0.)
    transitions = []
    previous = None
    max_relative_error = 0.
    minimum_candidate = math.inf
    maximum_candidate = 0.
    while solver.time < 3.:
        u, v = solver._plic_transport_velocities(solver.u, solver.v)
        speed = max(u.abs().max().item(), v.abs().max().item())
        advective_rate = speed / (.4 * h)
        viscous_rate = .5 * solver._stress_viscous_rate()
        combined_step = 1. / (advective_rate + viscous_rate)
        active = "capillary" if capillary_step <= combined_step else "advection_viscosity"
        candidate = min(capillary_step, combined_step)
        actual = solver.stable_time_step()
        relative_error = abs(actual-candidate) / candidate
        if relative_error > 3.e-14:
            raise ArithmeticError("accepted-step estimate disagrees with the two physical limits")
        if active != previous:
            transitions.append({"time_s": solver.time, "active": active})
        previous = active
        max_relative_error = max(max_relative_error, relative_error)
        minimum_candidate = min(minimum_candidate, actual)
        maximum_candidate = max(maximum_candidate, actual)
        dt = min(actual, 3. - solver.time)
        durations[active] += dt
        counts[active] += 1
        solver.step(dt)
    if not math.isclose(sum(durations.values()), 3., abs_tol=1.e-12, rel_tol=0.):
        raise ArithmeticError("limiter durations do not close the three-second trajectory")
    return dict(case=case, cells_per_diameter=cells, viscous_bound_iterations=iterations,
                capillary_step_s=capillary_step, counts=counts, duration_by_limit_s=durations,
                transitions=transitions, minimum_candidate_s=minimum_candidate,
                maximum_candidate_s=maximum_candidate, maximum_relative_step_error=max_relative_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(1, 2), required=True)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--iterations", type=int, choices=(0, 4), required=True)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = measure(args.case, args.cells, args.iterations)
    if args.check_against:
        expected, = (r for r in json.loads(args.check_against.read_bytes()) if
                     (r["case"], r["cells_per_diameter"], r["viscous_bound_iterations"]) ==
                     (args.case, args.cells, args.iterations))
        compare(result, expected)
    print(json.dumps(result, indent=2, allow_nan=False))
