#!/usr/bin/env python3
"""Benchmark runner for FVM-NACA0012-VISC: NACA0012 at Re=6e6, alpha=10 deg.

Uses the SimpleSolver (c-grid backend, BodyFittedSolver) with the
Spalart-Allmaras RANS model.  Results are saved to the --output directory
for cluster fetch.

The A2FD (Adams et al. 2007) reference values are Cl = 1.08 and
Cd = 0.0065 (2D RANS, Re = 6e6, alpha = 10 deg).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from tensorfvm.solver import SimpleSolver, SolverConfig


def run_benchmark(output_dir, max_iterations=2000, nx=128, ny=64,
                  reynolds=6e6, alpha_deg=10.0, turbulence_model="spalart-allmaras",
                  sa_freestream_ratio=3.0, velocity_relaxation=0.5,
                  pressure_relaxation=0.3, turbulence_relaxation=0.5,
                  pseudo_time_step=0.1, tolerance=1e-6,
                  domain_length=20.0, domain_height=16.0,
                  airfoil_x=6.0, airfoil_y=8.0, airfoil_chord=1.0,
                  density=1.225, inlet_velocity=1.0,
                  body_fitted_stretching=0.0, threads=1):
    """Run the NACA0012 RANS benchmark and return results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if threads and threads > 1:
        torch.set_num_threads(int(threads))

    # For C-grid, outer_boundary must be "channel" (far-field is only for body-fitted)
    # The C-grid mesh automatically labels outer faces as "far-field"
    config = SolverConfig(
        mesh_type="c-grid",
        airfoil_code="0012",
        reynolds=reynolds,
        angle_of_attack=alpha_deg,
        nx=nx,
        ny=ny,
        length=domain_length,
        height=domain_height,
        airfoil_x=airfoil_x,
        airfoil_y=airfoil_y,
        airfoil_chord=airfoil_chord,
        density=density,
        inlet_velocity=inlet_velocity,
        velocity_relaxation=velocity_relaxation,
        pressure_relaxation=pressure_relaxation,
        turbulence_model=turbulence_model,
        turbulence_relaxation=turbulence_relaxation,
        sa_freestream_ratio=sa_freestream_ratio,
        pseudo_time_step=pseudo_time_step,
        tolerance=tolerance,
        max_iterations=max_iterations,
        outer_boundary="channel",  # C-grid uses this but labels outer as far-field internally
        body_fitted_stretching=body_fitted_stretching,
        device="cpu",
    )

    solver = SimpleSolver(config)
    result = solver.solve()

    # Extract aerodynamic coefficients
    coefficients = result.aerodynamic_coefficients or {}
    cl_computed = float(coefficients.get("lift", float("nan")))
    cd_computed = float(coefficients.get("drag", float("nan")))

    # Near-wall resolution report (first cell centre distance -> y+ estimate
    # using the extracted wall shear, evaluated on the airfoil surface).
    yplus_stats = None
    try:
        yplus_stats = solver.wall_resolution_stats()
    except Exception:
        yplus_stats = None

    # Save result data
    result_data = {
        "nx": nx,
        "ny": ny,
        "total_cells": nx * ny,
        "body_fitted_stretching": body_fitted_stretching,
        "iterations": len(result.history),
        "converged": result.converged,
        "final_residuals": result.history[-1] if result.history else {},
        "cl_computed": cl_computed,
        "cd_computed": cd_computed,
        "surface_forces": result.surface_forces,
        "yplus_stats": yplus_stats,
        "force_history": result.force_history if hasattr(result, 'force_history') and result.force_history else [],
    }

    (output_dir / "result.json").write_text(
        json.dumps(result_data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return result_data


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NACA0012 RANS benchmark at Re=6e6, alpha=10 deg"
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/FVM-NACA0012-VISC/results"))
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=64)
    parser.add_argument("--reynolds", type=float, default=6e6)
    parser.add_argument("--Re", type=float, dest="reynolds", default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--t-end", type=float, default=None,
                        help="accepted for spec compatibility; the run is steady "
                             "(residual tolerance) and the steady forces are the "
                             "time-averaged forces")
    parser.add_argument("--yplus-max", type=float, default=None,
                        help="accepted for spec compatibility; reported y+ stats "
                             "are written to result.json")
    parser.add_argument("--turbulence-model", type=str, default="spalart-allmaras")
    parser.add_argument("--sa-freestream-ratio", type=float, default=3.0)
    parser.add_argument("--velocity-relaxation", type=float, default=0.5)
    parser.add_argument("--pressure-relaxation", type=float, default=0.3)
    parser.add_argument("--turbulence-relaxation", type=float, default=0.5)
    parser.add_argument("--pseudo-time-step", type=float, default=0.1)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--domain-length", type=float, default=20.0)
    parser.add_argument("--domain-height", type=float, default=16.0)
    parser.add_argument("--airfoil-x", type=float, default=6.0)
    parser.add_argument("--airfoil-y", type=float, default=8.0)
    parser.add_argument("--airfoil-chord", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=1.225)
    parser.add_argument("--inlet-velocity", type=float, default=1.0)
    parser.add_argument("--body-fitted-stretching", type=float, default=0.0,
                        help="wall-normal exponential stretching for the c-grid "
                             "(0 keeps the built-in 2.5)")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)

    if args.reynolds is None:
        args.reynolds = 6e6

    torch.set_num_threads(max(1, args.threads))

    try:
        result_data = run_benchmark(
            args.output,
            max_iterations=args.max_iterations,
            nx=args.nx,
            ny=args.ny,
            reynolds=args.reynolds,
            alpha_deg=args.alpha,
            turbulence_model=args.turbulence_model,
            sa_freestream_ratio=args.sa_freestream_ratio,
            velocity_relaxation=args.velocity_relaxation,
            pressure_relaxation=args.pressure_relaxation,
            turbulence_relaxation=args.turbulence_relaxation,
            pseudo_time_step=args.pseudo_time_step,
            tolerance=args.tolerance,
            domain_length=args.domain_length,
            domain_height=args.domain_height,
            airfoil_x=args.airfoil_x,
            airfoil_y=args.airfoil_y,
            airfoil_chord=args.airfoil_chord,
            density=args.density,
            inlet_velocity=args.inlet_velocity,
            body_fitted_stretching=args.body_fitted_stretching,
            threads=args.threads,
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        # Write failure result
        failure_data = {
            "error": str(error),
            "cl_computed": float("nan"),
            "cd_computed": float("nan"),
            "converged": False,
        }
        (args.output / "result.json").write_text(
            json.dumps(failure_data, indent=2, allow_nan=True) + "\n", encoding="utf-8"
        )
        return 1

    print(json.dumps(result_data, ensure_ascii=False, indent=2))
    return 0 if result_data.get("converged") else 2


if __name__ == "__main__":
    raise SystemExit(main())
