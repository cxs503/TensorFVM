"""Compare rebuilt and reused AMG cycles in the equal-density capillary tank."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.vof_free_surface_verification import (
    CapillaryWaveConfig,
    _standing_wave_initial_state,
)


class MeasuredSolver(TwoPhaseSolver):
    def _pressure_amg_preconditioner(self, *args):
        self.builds += 1
        return super()._pressure_amg_preconditioner(*args)


class RebuildSolver(MeasuredSolver):
    _step_amg_preconditioner = MeasuredSolver._pressure_amg_preconditioner


def compare(n, steps):
    c = CapillaryWaveConfig(
        nx=n,
        ny=n,
        L=2.0,
        H=2.0,
        h=1.0,
        wavelength=1.0,
        amplitude=0.01,
        g=0.0,
        sigma=1.0,
        rho_liquid=1.0,
        rho_gas=1.0,
        mu_liquid=0.0182571749236,
        mu_gas=0.0182571749236,
        sealed_lid=True,
        free_slip_lids=True,
        pressure_preconditioner="amg",
        momentum_transport="plic_fct",
    )
    solvers = [
        _standing_wave_initial_state(
            c, 0.0, 1.0, "graph_height", True, "plic", solver_type=t
        )[0]
        for t in (MeasuredSolver, RebuildSolver)
    ]
    for solver in solvers:
        solver.builds = 0
    timing = [[], []]
    max_difference = 0.0
    iteration_difference = 0
    for step in range(steps):
        dt = min(0.00304290519077, *(s.stable_time_step() for s in solvers))
        for i in (0, 1) if step % 2 else (1, 0):
            start = perf_counter()
            solvers[i].step(dt)
            timing[i].append(perf_counter() - start)
        a, b = solvers
        iteration_difference = max(
            iteration_difference,
            abs(a.cg_diagnostics["iterations"] - b.cg_diagnostics["iterations"]),
        )
        for field in ("alpha", "u", "v", "p"):
            max_difference = max(
                max_difference,
                float(torch.max(torch.abs(getattr(a, field) - getattr(b, field)))),
            )
    return dict(
        n=n,
        steps=steps,
        hierarchy_builds=[s.builds for s in solvers],
        median_step_seconds=[median(ts[1:]) for ts in timing],
        maximum_field_difference=max_difference,
        maximum_iteration_difference=iteration_difference,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("at least two steps are needed for timing after startup")
    print(
        json.dumps(
            [compare(n, args.steps) for n in args.cells], indent=2, allow_nan=False
        )
    )
