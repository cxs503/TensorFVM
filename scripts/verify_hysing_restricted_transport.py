"""Advect a coarsened Hysing field using conservative restrictions of the fine MAC velocities."""
import argparse
import json

import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry
from tensorfvm.vof_plic import advect_plic, common_gas_fraction, linear_half_face_velocities

if __package__:
    from .verify_hysing_geometric_overlap import advance, gas_occupancy, overlap_metrics, SKIRT_CUT_M
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_geometric_overlap import advance, gas_occupancy, overlap_metrics, SKIRT_CUT_M
    from verify_hysing_units import make_hysing_solver


def coarsen_cells(field):
    """Area-average each 2 by 2 block."""
    ny, nx = field.shape
    if ny % 2 or nx % 2:
        raise ValueError("both fine cell counts must be even")
    return field.reshape(ny//2, 2, nx//2, 2).mean(dim=(1, 3))


def coarsen_faces(u, v):
    """Area-average the two coplanar fine faces on each coarse face."""
    ny, nx = u.shape[0], v.shape[1]
    if u.shape != (ny, nx+1) or v.shape != (ny+1, nx) or ny % 2 or nx % 2:
        raise ValueError("expected even cell counts and matching staggered face shapes")
    return .5*(u[::2, ::2] + u[1::2, ::2]), .5*(v[::2, ::2] + v[::2, 1::2])


def skirt_transfer(ledger, row, area):
    """Signed contributions to skirt gas area in the sealed box (m² per step)."""
    flux = ledger["gas_flux_y"][row]
    return dict(upward=-float(flux.clamp_min(0.).sum())*area,
                downward=float((-flux).clamp_min(0.).sum())*area,
                compression=float(ledger["gas_compression"][:row].sum())*area,
                bounds=float(ledger["gas_bounds_change"][:row].sum())*area)


def replay(solver, end, *, split_error=False, half_face_velocities=False, linear_velocity=False):
    """Compare coarse PLIC transport to the restricted fine phase at matched times."""
    if linear_velocity and half_face_velocities:
        raise ValueError("choose one source for half-face speeds")
    start = solver.time
    if end <= start:
        raise ValueError("end must be later than the saved state")
    coarse = coarsen_cells(solver.alpha)
    dx, dy = 2*solver.dx, 2*solver.dy
    row = round(SKIRT_CUT_M/dy)
    method = solver.tp.plic_reconstruction
    steps = 0
    initial = float((1.-coarse).sum())*dx*dy
    initial_skirt = float((1.-coarse[:row]).sum())*dx*dy
    transfers = {name: {} for name in ("fine", "reset_coarse", "evolving_coarse")}
    while solver.time < end:
        dt = min(end-solver.time, solver.stable_time_step())
        if half_face_velocities:
            u = torch.stack((solver.u[::2, ::2], solver.u[1::2, ::2]), dim=-1)
            v = torch.stack((solver.v[::2, ::2], solver.v[::2, 1::2]), dim=-1)
        else:
            u, v = coarsen_faces(solver.u, solver.v)
            if linear_velocity:
                u, v = linear_half_face_velocities(u, v)
        if split_error:
            reset = coarsen_cells(solver.alpha)
        solver.step(dt)
        order = "xy" if solver.plic_flux_ledger["first_axis"] == 1 else "yx"
        options = dict(order=order, split_compression=True, conservative_bounds=True, reconstruction=method,
                       half_face_velocities=half_face_velocities or linear_velocity)
        coarse_ledger = {} if split_error else None
        coarse = advect_plic(coarse, u, v, dt, dx, dy, flux_ledger=coarse_ledger, **options)
        if split_error:
            reset_ledger = {}
            advect_plic(reset, u, v, dt, dx, dy, flux_ledger=reset_ledger, **options)
            for name, ledger, cut, area in (
                    ("fine", solver.plic_flux_ledger, 2*row, solver.dx*solver.dy),
                    ("reset_coarse", reset_ledger, row, dx*dy),
                    ("evolving_coarse", coarse_ledger, row, dx*dy)):
                totals = transfers[name]
                for component, value in skirt_transfer(ledger, cut, area).items():
                    totals[component] = totals.get(component, 0.) + value
        steps += 1
    fine_average = coarsen_cells(solver.alpha)
    shared = common_gas_fraction(coarse, fine_average, reconstruction=method)
    result = dict(start_s=start, end_s=solver.time, fine_steps=steps, reconstruction=method,
                  fine_dx_m=solver.dx, fine_dy_m=solver.dy, initial_gas_m2=initial,
                  initial_skirt_m2=initial_skirt,
                  overlap=overlap_metrics(1.-fine_average, 1.-coarse, shared, dx, dy))
    for name, alpha in (("restricted_fine", fine_average), ("coarse_transport", coarse)):
        gas = 1.-alpha
        result[name] = dict(skirt_m2=float(gas[:row].sum())*dx*dy, skirt_occupancy=gas_occupancy(gas[:row]),
                            gas_drift_m2=float(gas.sum())*dx*dy-initial,
                            gas_loops=interface_geometry(alpha, dx, dy)["gas_loops"])
    if linear_velocity:
        result["linear_half_face_velocities"] = True
    if half_face_velocities:
        result["half_face_velocities"] = True
    if split_error:
        local = {k: v-transfers["fine"][k] for k, v in transfers["reset_coarse"].items()}
        history = {k: v-transfers["reset_coarse"][k] for k, v in transfers["evolving_coarse"].items()}
        excess = result["coarse_transport"]["skirt_m2"] - result["restricted_fine"]["skirt_m2"]
        result["skirt_error_m2"] = dict(transfers=transfers, single_step=local, accumulated_state=history,
                                        terminal_excess=excess, closure=excess-sum(local.values())-sum(history.values()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, default=64)
    parser.add_argument("--start", type=float, default=2.4)
    parser.add_argument("--end", type=float, default=2.5)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--linear-velocity", action="store_true", help="reconstruct half-face speeds using coarse MAC velocities alone")
    source.add_argument("--half-face-velocities", action="store_true", help="retain each fine normal speed on its half of the coarse face")
    parser.add_argument("--split-error", action="store_true", help="reset a coarse copy at every step to separate local and accumulated phase errors")
    parser.add_argument("--exact-disc", action="store_true")
    args = parser.parse_args()
    if args.cpd < 16 or args.cpd % 16 or not 0. <= args.start < args.end <= 3.:
        parser.error("use a positive multiple of 16 and times in increasing order from 0 to 3 s")
    solver = make_hysing_solver(2, args.cpd, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True,
                                pressure_preconditioner="amg", exact_disc=args.exact_disc)
    advance(solver, args.start)
    print(json.dumps(replay(solver, args.end, split_error=args.split_error, half_face_velocities=args.half_face_velocities, linear_velocity=args.linear_velocity), indent=2, allow_nan=False))
