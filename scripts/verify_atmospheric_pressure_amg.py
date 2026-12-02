"""Measure pressure recovery and continuity in a variable-density atmospheric tank."""
import argparse
import json
import math

import torch

from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, _standing_wave_initial_state


def manufactured(nx, ny, method):
    cfg = CapillaryWaveConfig(nx=nx, ny=ny, pressure_preconditioner=method)
    solver, x = _standing_wave_initial_state(cfg, cfg.g, cfg.sigma, "graph_height", True)
    y = (torch.arange(ny, dtype=x.dtype) + .5) * solver.dy
    # Zero normal gradient at the sides and floor, zero pressure on the top face.
    exact = (1. + .25*torch.cos(math.tau*x/cfg.L)) * torch.cos(math.pi*y[:, None]/(2*cfg.H))
    rho = solver.rho_field
    dt = .01
    u = torch.zeros_like(solver.u)
    v = torch.zeros_like(solver.v)
    u[:, 1:-1] = dt*exact.diff(dim=1)/(solver.dx*.5*(rho[:, :-1] + rho[:, 1:]))
    v[1:-1] = dt*exact.diff(dim=0)/(solver.dy*.5*(rho[:-1] + rho[1:]))
    v[-1] = -dt*exact[-1]/(.5*solver.dy*rho[-1])
    pressure = solver._projection_pressure(u, v, dt)
    u, v = solver._velocity_correction(u, v, pressure, dt)
    divergence = u.diff(dim=1)/solver.dx + v.diff(dim=0)/solver.dy
    return dict(nx=nx, ny=ny, method=method, iterations=solver.cg_diagnostics["iterations"],
                converged=solver.cg_diagnostics["converged"], exact_mean_pa=float(exact.mean()),
                pressure_mean_pa=float(pressure.mean()), pressure_max_error_pa=float((pressure-exact).abs().max()),
                velocity_max_error_m_s=max(float(u.abs().max()), float(v.abs().max())),
                divergence_max_s_inv=float(divergence.abs().max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ny", type=int, nargs="+", default=[30, 120, 240])
    args = parser.parse_args()
    runs = [manufactured(20, ny, method) for ny in args.ny for method in ("jacobi", "amg")]
    print(json.dumps(runs, indent=2, allow_nan=False))
