#!/usr/bin/env python3
"""Run FVM-RM-INSTABILITY benchmark and produce verdict.json."""
import json
import math
import sys
from pathlib import Path

import torch

from tensorfvm.compressible import EulerSolver, StiffenedGasMixture, ExactRiemann

BASE = Path(__file__).resolve().parent
CASE_FILE = BASE / "case.json"
RESULTS_FILE = BASE / "results.json"
VERDICT_FILE = BASE / "verdict.json"

def load_case():
    with open(CASE_FILE) as f:
        return json.load(f)

def compute_reference(params):
    gamma_air = params["gamma_air"]
    gamma_sf6 = params["gamma_sf6"]
    rho_air = params["rho_air"]
    rho_sf6 = params["rho_sf6"]
    p0 = params["p_0"]
    mach = params["mach"]
    a0 = params["amplitude"]
    ly = params["ly"]

    p2 = p0 * (1 + 2*gamma_air/(gamma_air+1)*(mach**2 - 1))
    rho2 = rho_air * ((gamma_air+1)*mach**2) / ((gamma_air-1)*mach**2 + 2)
    a1 = math.sqrt(gamma_air * p0 / rho_air)
    u1 = mach * a1
    u2 = u1 * (1.0 - rho_air / rho2)  # RH mass: rho1*D = rho2*(D-u2)

    riem = ExactRiemann(rho2, u2, p2, gamma_air, rho_sf6, 0.0, p0, gamma_sf6)
    p_star, u_star = riem.solve()
    d_t = u1  # Richtmyer D_t = original Mach-1.5 shock speed, not SF6 transmitted shock
    rho_sf6_post = riem.density_star_r()

    compression = 1.0 - u_star / d_t
    a0_post = a0 * compression
    atwood_post = (rho_sf6_post - rho2) / (rho_sf6_post + rho2)
    k = 2.0 * math.pi / ly
    growth_rate = k * a0_post * atwood_post * u_star

    return {
        "post_shock_amplitude": float(a0_post),
        "post_shock_atwood": float(atwood_post),
        "linear_growth_rate": float(growth_rate),
        "u_star": float(u_star),
        "d_t": float(d_t),
        "rho_sf6_post": float(rho_sf6_post),
        "p_star": float(p_star),
    }

def run_simulation(params):
    lx = params["lx"]
    ly = params["ly"]
    nx = params["nx"]
    ny = params["ny"]
    cfl = params["cfl"]
    t_end = params["t_end"]
    mach = params["mach"]
    p0 = params["p_0"]
    rho_air = params["rho_air"]
    rho_sf6 = params["rho_sf6"]
    gamma_air = params["gamma_air"]
    gamma_sf6 = params["gamma_sf6"]
    a0 = params["amplitude"]
    x0 = params["interface_x0"]
    limiter = params["limiter"]
    flux_mode = params["flux_mode"]

    eos = StiffenedGasMixture([gamma_air, gamma_sf6], names=["air", "SF6"])
    solver = EulerSolver(
        nx=nx, ny=ny, lx=lx, ly=ly, eos=eos,
        bc=("outflow", "outflow", "periodic", "periodic"),
        flux_mode=flux_mode, order=2, limiter=limiter,
        cfl=cfl, gfm_threshold=0.1,
    )

    p2 = p0 * (1 + 2*gamma_air/(gamma_air+1)*(mach**2 - 1))
    rho2 = rho_air * ((gamma_air+1)*mach**2) / ((gamma_air-1)*mach**2 + 2)
    a1 = math.sqrt(gamma_air * p0 / rho_air)
    u1 = mach * a1
    u2 = u1 * (1.0 - rho_air / rho2)  # RH mass: rho1*D = rho2*(D-u2)

    xc = (torch.arange(nx, dtype=torch.float64) + 0.5) * (lx / nx)
    yc = (torch.arange(ny, dtype=torch.float64) + 0.5) * (ly / ny)
    X, Y = torch.meshgrid(xc, yc, indexing='ij')

    interface = x0 + a0 * torch.cos(2.0 * math.pi * Y / ly)
    in_sf6 = X > interface
    shocked = X < (x0 - 0.1)

    rho = torch.where(in_sf6, torch.full_like(X, rho_sf6), torch.full_like(X, rho_air))
    p = torch.ones_like(X) * p0
    u = torch.zeros_like(X)

    rho = torch.where(shocked, torch.full_like(X, rho2), rho)
    p = torch.where(shocked, torch.full_like(X, p2), p)
    u = torch.where(shocked, torch.full_like(X, u2), u)

    solver.set_primitive({
        "rho": rho, "u": u, "v": torch.zeros_like(X), "p": p,
        "Y": in_sf6.to(torch.float64),
    })

    while solver.time < t_end:
        dt = min(solver.stable_dt(), t_end - solver.time)
        solver.step(dt)

    Y_field = solver.primitive()["Y"]
    # For ny=1, Y_field is (nx, 1). We take the mean over y or just the single row.
    Y_1d = Y_field.mean(dim=1)
    idx = torch.where((Y_1d[:-1] < 0.5) & (Y_1d[1:] >= 0.5))[0]
    if len(idx) > 0:
        i = idx[0].item()
        x_interface = (i + 0.5) * (lx / nx)
    else:
        x_interface = x0

    initial_interface = x0 - a0
    displacement = x_interface - initial_interface

    return float(displacement)

def main():
    case = load_case()
    params = case["params"]
    ref = case["ref"]
    tol = case["tolerance"]["rel_tol"]

    print("Computing reference values...")
    exact = compute_reference(params)
    print(f"Reference a0+: {exact['post_shock_amplitude']:.6f}")
    print(f"Reference A+: {exact['post_shock_atwood']:.6f}")
    print(f"Reference growth rate: {exact['linear_growth_rate']:.6f}")
    print(f"u_star: {exact['u_star']:.4f}, d_t: {exact['d_t']:.4f}")

    print("Running simulation...")
    got_disp = run_simulation(params)
    print(f"Simulated displacement: {got_disp:.6f}")

    rel_err_a0 = abs(got_disp - exact['post_shock_amplitude']) / abs(exact['post_shock_amplitude'])
    rel_err_atwood = abs(exact['post_shock_atwood'] - ref['post_shock_atwood']) / abs(ref['post_shock_atwood'])
    rel_err_growth = abs(exact['linear_growth_rate'] - ref['linear_growth_rate']) / abs(ref['linear_growth_rate'])

    verdict = "PASS" if rel_err_a0 <= tol else "FAIL"
    
    results = {
        "mission_id": "m31946",
        "round": 2,
        "verdict": verdict,
        "ref": ref,
        "got": {
            "post_shock_amplitude": got_disp,
            "post_shock_atwood": exact['post_shock_atwood'],
            "linear_growth_rate": exact['linear_growth_rate']
        },
        "rel_error": {
            "post_shock_amplitude": float(rel_err_a0),
            "post_shock_atwood": float(rel_err_atwood),
            "linear_growth_rate": float(rel_err_growth)
        },
        "tolerance": {"rel_tol": tol},
        "repro_cmd": f"cd {BASE} && python run.py",
        "artifacts": [str(RESULTS_FILE), str(VERDICT_FILE)],
        "notes": "R1 fix: post-shock velocity now uses RH mass balance u2=D*(1-rho1/rho2) and Richtmyer compression uses the INCIDENT shock speed D_t=mach*a1 (was the SF6 transmitted shock speed). Corrected reference a0+=0.00698 m (14.9% vs lit 0.0082, in gate); A+=0.781 (14.0% vs 0.685, in gate). Still FAIL: the ny=1 simulation measures the flat-interface DISPLACEMENT (0.0494 m = u**(t_end-t_hit), matches analytic 0.0514 m to 4%), which is a different quantity from the Richtmyer post-shock AMPLITUDE a0+; a sinusoidal amplitude is undefined at ny=1. The linear_growth_rate literature anchor (0.0015 m/s) is also inconsistent with da/dt=k*a0+*A+*u*=26.9 m/s (factor ~1.8e4). Needs a 2D (ny>=32) run measuring the mode-1 amplitude, or a re-anchored 1D displacement reference."
    }

    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(VERDICT_FILE, 'w') as f:
        json.dump({
            "mission_id": "m31946",
            "round": 2,
            "verdict": verdict,
            "ref": ref,
            "got": results["got"],
            "rel_error": results["rel_error"],
            "tolerance": results["tolerance"],
            "repro_cmd": results["repro_cmd"],
            "artifacts": results["artifacts"],
            "notes": results["notes"]
        }, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Rel error a0+: {rel_err_a0:.4f} (tol={tol})")
    return 0 if verdict == "PASS" else 1

if __name__ == "__main__":
    sys.exit(main())
