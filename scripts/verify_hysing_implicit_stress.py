"""Measure a time-weighted viscous MAC vortex against exact space and time decay rates."""

import argparse
import json
import math
import time

import torch

from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def decay(n, steps, end=0.2, theta=1.0, mode=1, sdirk2=False):
    if not 1 <= mode < n:
        raise ValueError(
            "vortex mode must lie between one and the cell count minus one"
        )
    wave = mode * math.pi
    grid = GridConfig(nx=n, ny=2 * n, length=1.0, height=2.0)
    viscosity = 0.1
    config = TwoPhaseConfig(
        enabled=True,
        top_atmosphere=False,
        sealed_pressure_gauge=True,
        hysing_walls=True,
        free_slip_lids=True,
        conservative_viscous_stress=True,
        implicit_viscous_stress=True,
        viscous_theta=theta,
        viscous_sdirk2=sdirk2,
        rho_liquid=1.0,
        rho_gas=1.0,
        mu_liquid=viscosity,
        mu_gas=viscosity,
        gravity=0.0,
        surface_tension=False,
    )
    solver = TwoPhaseSolver(grid, config)
    solver.set_alpha(torch.ones_like(solver.alpha))
    x = torch.arange(n + 1, dtype=solver.u.dtype) * solver.dx
    y = torch.arange(2 * n + 1, dtype=solver.v.dtype) * solver.dy
    # Vertex streamfunction vanishes on the walls. Its MAC curl is exactly solenoidal.
    psi = torch.sin(wave * x) * torch.sin(wave * y[:, None])
    psi[:, [0, -1]] = psi[[0, -1], :] = 0.0
    solver.u = psi.diff(dim=0) / solver.dy
    solver.v = -psi.diff(dim=1) / solver.dx
    initial_u, initial_v = solver.u.clone(), solver.v.clone()
    dt = end / steps
    solver.tp.implicit_viscous_stress = False
    explicit_limit = solver.stable_time_step()
    solver.tp.implicit_viscous_stress = True
    for _ in range(steps):
        solver.step(dt)
    discrete_rate = viscosity * sum(
        (2.0 * math.sin(0.5 * wave * h) / h) ** 2 for h in (solver.dx, solver.dy)
    )
    discrete_amplitude = (
        (1.0 - (1.0 - theta) * dt * discrete_rate) / (1.0 + theta * dt * discrete_rate)
    ) ** steps
    if sdirk2:
        gamma = 1 - 1 / math.sqrt(2)
        z = discrete_rate * dt
        discrete_amplitude = ((1 - (1 - 2 * gamma) * z) / (1 + gamma * z)**2)**steps
    semidiscrete = math.exp(-discrete_rate * end)
    exact = math.exp(-2.0 * viscosity * wave**2 * end)
    amplitude = float(
        (solver.u * initial_u).sum() + (solver.v * initial_v).sum()
    ) / float(initial_u.square().sum() + initial_v.square().sum())
    return dict(
        cells_x=n,
        viscous_sdirk2=sdirk2,
        mode=mode,
        viscous_theta=theta,
        semidiscrete_relative_error=amplitude / semidiscrete - 1.0
        if semidiscrete
        else None,
        steps=steps,
        time_s=solver.time,
        dt_s=dt,
        explicit_stable_step_s=explicit_limit,
        discrete_amplitude=discrete_amplitude,
        continuum_amplitude=exact,
        measured_amplitude=amplitude,
        continuum_relative_error=amplitude / exact - 1.0 if exact else None,
        discrete_field_max_error=max(
            float((solver.u - initial_u * discrete_amplitude).abs().max()),
            float((solver.v - initial_v * discrete_amplitude).abs().max()),
        ),
        maximum_divergence_s_inv=max(item["continuity"] for item in solver.history),
    )


def time_case_two(n, implicit, end):
    solver = make_hysing_solver(
        2,
        n,
        "plic",
        mass_momentum=True,
        harmonic_vertex=True,
        conservative_stress=True,
        pressure_preconditioner="amg",
        flux_corrected_momentum=True,
        implicit_viscous_stress=implicit,
    )
    start = time.process_time()
    while solver.time < end:
        solver.step(min(end - solver.time, solver.stable_time_step()))
    return dict(
        n=n,
        implicit=implicit,
        time_s=solver.time,
        steps=len(solver.history),
        cpu_seconds=time.process_time() - start,
        viscous_iterations=sum(
            item.get("viscous_iterations", 0) for item in solver.history
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument(
        "--timing", action="store_true", help="measure CPU cost through 0.5 s of Case 2"
    )
    parser.add_argument(
        "--viscous-theta",
        type=float,
        default=1.0,
        help="implicit stress weight for the decay experiment",
    )
    parser.add_argument(
        "--mode",
        type=int,
        default=1,
        help="vortex wavenumber as a multiple of pi per metre",
    )
    parser.add_argument("--sdirk2", action="store_true")
    args = parser.parse_args()
    if args.timing and (args.viscous_theta != 1.0 or args.mode != 1 or args.sdirk2):
        parser.error("the timing comparison uses backward Euler")
    if min(args.cells) < 4 or min(args.steps) < 1:
        parser.error("use at least four cells and positive step counts")
    if args.timing:
        for implicit in (True, False):
            time_case_two(8, implicit, 0.02)
        result = [
            time_case_two(n, implicit, 0.5)
            for n in args.cells
            for implicit in (False, True, True, False)
        ]
    else:
        result = [
            decay(n, steps, theta=args.viscous_theta, mode=args.mode, sdirk2=args.sdirk2)
            for n in args.cells
            for steps in args.steps
        ]
    print(json.dumps(result, indent=2, allow_nan=False))
