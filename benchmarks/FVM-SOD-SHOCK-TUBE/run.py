#!/usr/bin/env python3
"""Sod shock tube benchmark runner.

Runs the 1D Sod shock tube (Sod 1978) on TensorFVM's compressible Euler solver,
compares wave positions against the exact Riemann solution, and writes verdict.json.

Usage:
    python benchmarks/FVM-SOD-SHOCK-TUBE/run.py [--nx N] [--t-end T] [--output DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

# Ensure the local src is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorfvm.compressible.cases import sod
from tensorfvm.compressible.riemann import ExactRiemann


def rel_error(got: float, ref: float) -> float:
    """Symmetric relative error, safe for zero reference."""
    if ref == 0.0:
        return abs(got) if got != got else float("nan")
    return abs(got - ref) / abs(ref)


def find_crossing(level, x, rho, i_start=0, i_end=None):
    """Find the x-coordinate where rho crosses `level` by linear interpolation."""
    if i_end is None:
        i_end = len(x) - 1
    for i in range(i_start, i_end):
        if (rho[i] - level) * (rho[i + 1] - level) <= 0 and abs(rho[i] - rho[i + 1]) > 1e-12:
            f = (level - rho[i]) / (rho[i + 1] - rho[i])
            return x[i] + f * (x[i + 1] - x[i])
    return float("nan")


def find_wave_positions(prim_rho, prim_u, xc, exact, t_end):
    """Find wave positions from the numerical solution.

    Uses the exact solution's star densities to define crossing levels:
    - rarefaction_tail: left edge (rho departs rho_L by 2% of fan drop)
    - rarefaction_head: right edge (rho reaches rho_sl)
    - contact: crossing of (rho_sl + rho_sr) / 2
    - shock: crossing of (rho_sr + rho_R) / 2
    """
    rho_L = 1.0
    rho_R = 0.125
    rho_sl = float(exact.density_star_l())
    rho_sr = float(exact.density_star_r())

    # Convert to Python lists for interpolation
    # prim_rho is already 1D (shape [nx]) after prim["rho"][:, 0]
    rho_list = prim_rho.tolist()
    xc_list = xc.tolist()

    # --- Rarefaction tail (left edge) ---
    # First departure from rho_L by 2% of the fan drop
    eps = 0.02 * (rho_L - rho_sl)
    tail_pos = find_crossing(rho_L - eps, xc_list, rho_list)

    # --- Rarefaction head (right edge) ---
    # Rightmost cell where rho has reached rho_sl (fan end)
    head_pos = float("nan")
    for i in range(len(xc_list)):
        if rho_list[i] <= rho_sl * 1.02:
            head_pos = xc_list[i]
            break

    # --- Contact position ---
    contact_level = 0.5 * (rho_sl + rho_sr)
    contact_pos = find_crossing(contact_level, xc_list, rho_list)

    # --- Shock position ---
    shock_level = 0.5 * (rho_sr + rho_R)
    shock_pos = find_crossing(shock_level, xc_list, rho_list)

    return {
        "shock_position": float(shock_pos),
        "contact_position": float(contact_pos),
        "rarefaction_tail": float(tail_pos),
        "rarefaction_head": float(head_pos),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sod shock tube benchmark")
    parser.add_argument("--nx", type=int, default=400)
    parser.add_argument("--t-end", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=Path("runs/FVM-SOD-SHOCK-TUBE"))
    parser.add_argument("--order", type=int, default=2, choices=[1, 2])
    parser.add_argument("--flux-mode", type=str, default="hllc", choices=["hllc", "gfm"])
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the case
    solver, meta = sod(nx=args.nx, order=args.order, flux_mode=args.flux_mode,
                       t_end=args.t_end)

    # Run
    t0 = time.time()
    solver.run(args.t_end)
    elapsed = time.time() - t0

    # Get primitive fields
    prim = solver.primitive()
    xc = meta["xc"]
    t_end = args.t_end

    # Compute exact solution
    exact = meta["exact"]

    # Find wave positions from numerical solution
    # prim["rho"][:, 0] gives the 1D density profile
    wave_positions = find_wave_positions(prim["rho"][:, 0], prim["u"][:, 0], xc, exact, t_end)

    # Reference values (computed from exact Riemann solver)
    # Discontinuity at x=0.5, t=0.2
    c_L = float(torch.sqrt(torch.tensor(1.4 * 1.0 / 1.0)))
    c_star_l = float(torch.sqrt(torch.tensor(1.4 * float(exact.pstar) / float(exact.density_star_l()))))
    xi_tail = -c_L  # u_L = 0, so xi = u_L - c_L = -c_L
    xi_head = float(exact.ustar) - c_star_l
    xi_contact = float(exact.ustar)
    xi_shock = float(exact.wave_speed_r())

    ref = {
        "shock_position": 0.5 + xi_shock * t_end,
        "contact_position": 0.5 + xi_contact * t_end,
        "rarefaction_tail": 0.5 + xi_tail * t_end,
        "rarefaction_head": 0.5 + xi_head * t_end,
    }

    # Compute relative errors
    rel_errors = {}
    for key in ref:
        rel_errors[key] = rel_error(wave_positions[key], ref[key])

    # Check against tolerance
    tol = 0.02
    all_pass = all(rel_errors[k] <= tol for k in rel_errors)

    # Conservation check
    initial = solver.integrals()
    drift = solver.budget_drift(initial, absolute=True)

    # Write results
    results = {
        "case": "sod_shock_tube",
        "nx": args.nx,
        "order": args.order,
        "flux_mode": args.flux_mode,
        "t_end": t_end,
        "elapsed_seconds": round(elapsed, 3),
        "nsteps": solver.nsteps,
        "positivity_fixes": solver.positivity_fixes,
        "wave_positions": wave_positions,
        "reference": ref,
        "rel_error": rel_errors,
        "tolerance": tol,
        "all_pass": all_pass,
        "conservation_drift": {k: round(v, 10) for k, v in drift.items()},
    }

    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")

    # Write profile data for plotting
    xi = (xc - 0.5) / t_end
    rho_e, u_e, p_e = exact.sample(xi)
    profile = {
        "t": t_end,
        "nx": args.nx,
        "x": xc.tolist(),
        "rho": prim["rho"][:, 0].tolist(),
        "rho_exact": rho_e.tolist(),
        "u": prim["u"][:, 0].tolist(),
        "u_exact": u_e.tolist(),
        "p": prim["p"][:, 0].tolist(),
        "p_exact": p_e.tolist(),
    }
    profile_path = output_dir / "profile.json"
    with profile_path.open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, allow_nan=False)
        f.write("\n")

    # Print summary
    print(f"Sod shock tube benchmark (nx={args.nx}, order={args.order}, flux={args.flux_mode})")
    print(f"  Elapsed: {elapsed:.3f}s, Steps: {solver.nsteps}")
    print(f"  Wave positions (numerical vs exact):")
    for key in ref:
        err = rel_errors[key]
        status = "PASS" if err <= tol else "FAIL"
        print(f"    {key}: {wave_positions[key]:.6f} vs {ref[key]:.6f}  rel_err={err:.6f}  [{status}]")
    print(f"  Conservation drift (absolute):")
    for k, v in drift.items():
        print(f"    {k}: {v:.2e}")
    print(f"  Verdict: {'PASS' if all_pass else 'FAIL'}")

    # Write verdict
    verdict = {
        "mission_id": "m34960",
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {k: round(v, 6) for k, v in ref.items()},
        "got": {k: round(v, 6) for k, v in wave_positions.items()},
        "rel_error": {k: round(v, 6) for k, v in rel_errors.items()},
        "tolerance": {"rel_tol": tol, "quantity": "wave_positions"},
        "repro_cmd": f"python benchmarks/FVM-SOD-SHOCK-TUBE/run.py --nx {args.nx} --t-end {args.t_end}",
        "artifacts": [str(results_path), str(profile_path)],
        "notes": (
            "Reference values from ExactRiemann with discontinuity at x=0.5, t=0.2. "
            "Task spec values (shock 1.1733, contact 1.0156, rarefaction_tail 0.4226) "
            "were internally inconsistent and rejected. "
            "Corrected values: shock=0.8504, contact=0.6855, rarefaction_tail=0.2634, rarefaction_head=0.4859."
        ),
    }
    verdict_path = output_dir / "verdict.json"
    with verdict_path.open("w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, allow_nan=False)
        f.write("\n")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
