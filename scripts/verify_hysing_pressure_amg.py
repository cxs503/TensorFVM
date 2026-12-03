"""Compare sealed pressure PCG preconditioners against a manufactured MAC projection."""
import argparse
import json
import math
import time

import torch

if __package__:
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_units import make_hysing_solver


def manufactured(n, method, case=2, *, initial_pressure_scale=None, pressure_rtol=1e-10, unit_scales=None):
    solver = make_hysing_solver(case, n, "plic", pressure_preconditioner=method, pressure_rtol=pressure_rtol,
                                unit_scales=unit_scales)
    units = solver.hysing_unit_scales
    length, speed = units.length_m, units.velocity_m_s
    pressure_unit = units.density_kg_m3 * speed**2
    nx, ny = solver.nx, solver.ny
    x = torch.arange(nx+1, dtype=solver.p.dtype) / nx
    y = torch.arange(ny+1, dtype=solver.p.dtype) / ny
    xc, yc = .5*(x[:-1]+x[1:]), .5*(y[:-1]+y[1:])
    exact = torch.cos(2.*math.pi*xc) * torch.cos(math.pi*yc[:, None])
    exact -= exact.mean()
    exact /= pressure_unit
    stream = torch.sin(math.pi*x) * torch.sin(2.*math.pi*y[:, None])
    stream /= length * speed
    stream[[0, -1], :] = 0.
    stream[:, [0, -1]] = 0.
    u = stream.diff(dim=0) / solver.dy
    v = -stream.diff(dim=1) / solver.dx
    dt = .01 * speed / length
    predicted_u, predicted_v = u.clone(), v.clone()
    rho = solver.rho_field
    predicted_u[:, 1:-1] += dt*exact.diff(dim=1)/(solver.dx*.5*(rho[:, 1:]+rho[:, :-1]))
    predicted_v[1:-1] += dt*exact.diff(dim=0)/(solver.dy*.5*(rho[1:]+rho[:-1]))
    if initial_pressure_scale is not None:
        solver.tp.warm_start_pressure = True
        solver._last_dp = initial_pressure_scale * exact
    start = time.perf_counter()
    pressure = solver._projection_pressure(predicted_u, predicted_v, dt)
    elapsed = time.perf_counter() - start
    corrected_u, corrected_v = solver._velocity_correction(predicted_u, predicted_v, pressure, dt)
    return dict(cells_per_diameter=n, case=case, method=method,
                density_ratio=solver.tp.rho_liquid/solver.tp.rho_gas,
                iterations=solver.cg_diagnostics["iterations"], converged=solver.cg_diagnostics["converged"],
                residual=solver.cg_diagnostics["residual"]*speed**2, rhs_norm=solver.cg_diagnostics["rhs_norm"]*speed**2,
                pressure_max_error_pa=pressure_unit*float((pressure-exact).abs().max()),
                pressure_mean_pa=pressure_unit*float(pressure.mean()),
                velocity_max_error_m_s=speed*max(float((corrected_u-u).abs().max()), float((corrected_v-v).abs().max())),
                divergence_max_s_inv=(speed/length)*float((corrected_u.diff(dim=1)/solver.dx +
                                            corrected_v.diff(dim=0)/solver.dy).abs().max()),
                projection_seconds=elapsed)


def coupled(n, steps):
    methods = ("jacobi", "amg")
    solvers = {m: make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                    harmonic_vertex=True, pressure_preconditioner=m) for m in methods}
    iterations = dict.fromkeys(methods, 0)
    elapsed = dict.fromkeys(methods, 0.)
    peak = dict(alpha=0., velocity_m_s=0., pressure_pa=0.)
    for _ in range(steps):
        dt = min(s.stable_time_step() for s in solvers.values())
        for m, solver in solvers.items():
            start = time.perf_counter()
            solver.step(dt)
            elapsed[m] += time.perf_counter() - start
            iterations[m] += solver.cg_diagnostics["iterations"]
        a, b = solvers.values()
        peak["alpha"] = max(peak["alpha"], float((a.alpha-b.alpha).abs().max()))
        peak["velocity_m_s"] = max(peak["velocity_m_s"], float((a.u-b.u).abs().max()),
                                   float((a.v-b.v).abs().max()))
        peak["pressure_pa"] = max(peak["pressure_pa"], float((a.p-b.p).abs().max()))
    return dict(cells_per_diameter=n, steps=steps, end_s=solvers["jacobi"].time,
                iterations=iterations, wall_seconds=elapsed, maximum_field_difference=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--pressure-tolerances", type=float, nargs="+", help="test relative tolerances on the manufactured Case 2 projection")
    parser.add_argument("--warm-start-control", action="store_true",
                        help="start from manufactured pressures inside and outside the solver tolerance")
    args = parser.parse_args()
    if args.pressure_tolerances:
        rows = []
        for n in args.cpd:
            for method in ("jacobi", "amg"):
                for tolerance in args.pressure_tolerances:
                    row = manufactured(n, method, pressure_rtol=tolerance)
                    row.pop("projection_seconds")
                    rows.append(dict(pressure_rtol=tolerance, **row))
        print(json.dumps(rows, indent=2, allow_nan=False))
        raise SystemExit(0)
    if args.warm_start_control:
        runs = []
        for n in args.cpd:
            for method in ("jacobi", "amg"):
                for scale in (1.+1.e-12, 1.01):
                    run = manufactured(n, method, initial_pressure_scale=scale)
                    runs.append(dict(initial_pressure_scale=scale, **run))
        print(json.dumps(runs, indent=2, allow_nan=False))
        raise SystemExit(0)
    result = dict(manufactured=[manufactured(n, method, case) for n in args.cpd for case in (1, 2)
                                for method in ("jacobi", "amg")],
                  coupled=[coupled(n, 12) for n in args.cpd])
    print(json.dumps(result, indent=2, allow_nan=False))
