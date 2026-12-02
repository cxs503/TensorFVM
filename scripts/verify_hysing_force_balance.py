"""Decompose one accepted Case 2 step with its actual variable-density projection."""
import argparse
import copy
import json

import torch

if __package__:
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_units import make_hysing_solver


def gas_mean(alpha, vertical):
    gas = 1.-alpha
    return float((gas*(vertical[1:]+vertical[:-1])).sum()/(2.*gas.sum()))


def decompose(solver, *, verify_faces=True):
    """Advance once, then project each predictor increment on the same updated density."""
    start = solver.time
    dt = solver.stable_time_step()
    alpha, u, v, p = solver.alpha, solver.u, solver.v, solver.p
    solver.step(dt)
    # Auxiliary pressure solves replace their diagnostics and warm-start vector.
    aux = copy.copy(solver)
    rho = aux.rho_field
    ru = .5*(rho[:, :-1]+rho[:, 1:])
    rv = .5*(rho[:-1]+rho[1:])
    visc_u, visc_v = aux._hysing_stress_forces(u, v)
    cap_u, cap_v = aux._csf_face_forces()
    adv_u, adv_v = aux._plic_momentum_increment(u, v, dt, ru, rv)
    gravity = torch.full_like(rv, -aux.tp.gravity)
    if aux.tp.pressure_form == "reduced":
        gravity *= (rv-aux.props.rho_liquid)/rv
    zero_u, zero_v = torch.zeros_like(ru), torch.zeros_like(rv)
    terms = dict(gravity=(zero_u, gravity), viscosity=(visc_u/ru, visc_v/rv),
                 capillarity=(zero_u if cap_u is None else cap_u/ru,
                              zero_v if cap_v is None else cap_v/rv),
                 advection=(adv_u/dt, adv_v/dt),
                 previous_pressure=(-p.diff(dim=1)/(aux.dx*ru), -p.diff(dim=0)/(aux.dy*rv)))
    gas = 1.-solver.alpha
    wu, wv = torch.zeros_like(u), torch.zeros_like(v)
    wv[1:-1] = .5*(gas[:-1]+gas[1:])/gas.sum()
    wu, wv = solver.projected_velocity_weights(wu, wv)
    wu, wv = wu[:, 1:-1], wv[1:-1]
    projected = {name:float((wu*du).sum() + (wv*dv).sum()) for name,(du,dv) in terms.items()}
    weighted_old = float((wu*u[:, 1:-1]).sum() + (wv*v[1:-1]).sum())
    projected["old_velocity_reprojection"] = (weighted_old-gas_mean(solver.alpha, v))/dt
    reweight = (gas_mean(solver.alpha, v)-gas_mean(alpha, v))/dt
    measured = (gas_mean(solver.alpha, solver.v)-gas_mean(alpha, v))/dt
    result = dict(start_s=start, end_s=solver.time, dt_s=dt, projected_m_s2=projected,
                  gas_weight_change_m_s2=reweight, measured_m_s2=measured,
                  closure_m_s2=measured-sum(projected.values())-reweight)
    if verify_faces:
        projected_u, projected_v = torch.zeros_like(u), torch.zeros_like(v)
        raw, direct = {}, {}
        for name, (du, dv) in terms.items():
            fu, fv = torch.zeros_like(u), torch.zeros_like(v)
            fu[:, 1:-1], fv[1:-1] = du, dv
            dp = aux._projection_pressure(fu, fv, 1.)
            if not aux.cg_diagnostics["converged"]:
                raise RuntimeError(f"auxiliary projection failed for {name}")
            au, av = aux._velocity_correction(fu, fv, dp, 1.)
            projected_u += au
            projected_v += av
            raw[name] = gas_mean(solver.alpha, fv)
            direct[name] = gas_mean(solver.alpha, av)
        dp = aux._projection_pressure(u, v, dt)
        if not aux.cg_diagnostics["converged"]:
            raise RuntimeError("old velocity reprojection failed")
        uu, vv = aux._velocity_correction(u, v, dp, dt)
        projected_u += (uu-u)/dt
        projected_v += (vv-v)/dt
        direct["old_velocity_reprojection"] = gas_mean(solver.alpha, (vv-v)/dt)
        result.update(raw_m_s2=raw, direct_m_s2=direct,
                      max_face_residual_m_s2=max(float((projected_u-(solver.u-u)/dt).abs().max()),
                                                 float((projected_v-(solver.v-v)/dt).abs().max())),
                      max_adjoint_difference_m_s2=max(abs(direct[k]-projected[k]) for k in direct))
    return result


def integrate(solver, start, end):
    """Sum accepted increments, interpolating only the two window endpoints."""
    if not solver.time <= start < end:
        raise ValueError("interval must start at or after the supplied state")
    totals = {}
    measured = reweight = elapsed = 0.
    steps = 0
    while solver.time < end:
        if solver.time + solver.stable_time_step() <= start:
            solver.step(solver.stable_time_step())
            continue
        row = decompose(solver, verify_faces=False)
        duration = min(end, row["end_s"])-max(start, row["start_s"])
        for name, acceleration in row["projected_m_s2"].items():
            totals[name] = totals.get(name, 0.) + duration*acceleration
        measured += duration*row["measured_m_s2"]
        reweight += duration*row["gas_weight_change_m_s2"]
        elapsed += duration
        steps += 1
    return dict(start_s=start, end_s=end, steps=steps, integrated_time_s=elapsed, projected_m_s=totals,
                gas_weight_change_m_s=reweight, measured_change_m_s=measured,
                closure_m_s=measured-reweight-sum(totals.values()))


def run(n, times, interval=None):
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True, pressure_preconditioner="amg")
    if interval is not None:
        return integrate(solver, *interval)
    rows = []
    for t in times:
        while solver.time < t:
            solver.step(solver.stable_time_step())
        rows.append(decompose(solver))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--times", nargs="+", type=float, default=[.20, .25, .45, .475, .50, .70, .75])
    parser.add_argument("--interval", nargs=2, type=float, metavar=("START", "END"))
    args = parser.parse_args()
    if args.interval and not 0. <= args.interval[0] < args.interval[1] <= 1.:
        parser.error("use an interval within the first second")
    if args.times != sorted(set(args.times)) or not all(0 <= t < 1 for t in args.times):
        parser.error("use increasing distinct observation times in the first second")
    print(json.dumps({n:run(n,args.times,args.interval) for n in args.cpd},indent=2,allow_nan=False))
