"""Locate upward and inward gas export during the last half second of Hysing Case 2."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import bubble_metrics, interface_geometry

if __package__:
    from .verify_hysing_geometric_overlap import compare as geometric_overlap
    from .extract_hysing_shape_reference import donor_band_slices
    from .verify_hysing_reference_grid import fraction_overlap, reference_fields
    from .verify_hysing_return_flow import DonorBandBudget, window
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_geometric_overlap import compare as geometric_overlap
    from extract_hysing_shape_reference import donor_band_slices
    from verify_hysing_reference_grid import fraction_overlap, reference_fields
    from verify_hysing_return_flow import DonorBandBudget, window
    from verify_hysing_units import make_hysing_solver


def outward_faces(ledger, rows, left, right):
    """Two mirroring boxes, both upper faces ordered from wall to centre."""
    x, y = ledger["gas_flux_x"], ledger["gas_flux_y"]
    upper = torch.stack((y[rows.stop, left], y[rows.stop, right].flip((0,))))
    centre = torch.stack((x[rows, left.stop], -x[rows, right.start]))
    return upper, centre


def snapshot(solver):
    metrics = bubble_metrics(solver.alpha, solver.dx, solver.dy, vertical_face_velocity=solver.v,
                             compute_circularity=False)
    return dict(time_s=solver.time, centroid_y_m=metrics["yc"], rise_velocity_m_s=metrics["rise_velocity"],
                gas_loops=interface_geometry(solver.alpha, solver.dx, solver.dy)["gas_loops"])


def terminal_trajectory_errors(snapshots):
    """Compare at each published curve's last sample using the enclosing observations."""
    path = (Path(__file__).resolve().parents[1] / "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing"
            / "hysing_trajectory_reference.json")
    curves = json.loads(path.read_text())["cases"]["2"]
    times = [s["time_s"] for s in snapshots]
    result = {}
    for group, observables in curves.items():
        result[group] = {}
        for name, series in observables.items():
            time, expected = max(series, key=lambda point: point[0])
            if not times[0] <= time <= times[-1]:
                raise ValueError("terminal reference outside the simulated window")
            measured = float(np.interp(time, times, [s[name] for s in snapshots]))
            result[group][name] = dict(time_s=time, expected=expected, measured=measured,
                                       signed_error=measured - expected)
    return result


def drainage(solver, fields, dt_factor=1.):
    """Measure late gas transport with an optional refinement of the adaptive time step."""
    if not 0. < dt_factor <= 1.:
        raise ValueError("late dt factor must lie in (0, 1]")
    steps = 0
    area = solver.dx*solver.dy
    rows, left, right = donor_band_slices(solver.dx, solver.dy)
    snapshots = [snapshot(solver)]
    windows = []
    for k in range(1, 6):
        end = 2.5 + k / 10.
        start = solver.time
        totals = [solver.alpha.new_zeros(2, left.stop - left.start),
                  solver.alpha.new_zeros(2, rows.stop - rows.start)]
        incoming = [torch.zeros_like(t) for t in totals]
        budget = DonorBandBudget(solver)
        while solver.time < end:
            # Preserve the baseline time integration. Report actual observation times.
            solver.step(min(3. - solver.time, dt_factor*solver.stable_time_step()))
            steps += 1
            ledger = solver.plic_flux_ledger
            budget.observe(ledger)
            for out, into, flux in zip(totals, incoming, outward_faces(ledger, rows, left, right)):
                out += flux.clamp_min(0.)*area
                into += (-flux).clamp_min(0.)*area
        rec = dict(start_s=start, end_s=solver.time, budget=budget.result(solver.alpha))
        for label, out, into in zip(("upper", "centre_side"), totals, incoming):
            rec[label] = dict(outgoing_m2=out.tolist(), incoming_m2=into.tolist())
        windows.append(rec)
        snapshots.append(snapshot(solver))
    references = {}
    simulated_gas = 1. - solver.alpha
    local = torch.cat([simulated_gas[rows, sl] for sl in (left, right)], dim=1)
    for name, gas in fields.items():
        target = torch.cat([gas[rows, sl] for sl in (left, right)], dim=1)
        union = float(torch.maximum(local, target).sum())
        references[name] = dict(gas_loops=interface_geometry(1.-gas, solver.dx, solver.dy)["gas_loops"],
                                skirt=fraction_overlap(simulated_gas, gas, solver.dx, solver.dy)["skirt"],
                                band_overlap=float(torch.minimum(local, target).sum())/union if union else 1.,
                                band_l1_m2=float((local-target).abs().sum())*area)
    return dict(dx_m=solver.dx, dy_m=solver.dy, late_dt_factor=dt_factor, late_steps=steps,
                late_curvature=solver.tp.csf_curvature,
                late_reconstruction=solver.tp.plic_reconstruction,
                windows=windows, snapshots=snapshots, references=references,
                terminal_trajectory_errors=terminal_trajectory_errors(snapshots))


def run(n, checkout, late_curvature, late_reconstruction="youngs", pressure_preconditioner="jacobi",
        exact_disc=False, late_dt_factor=1., measure_overlap=False, reconstruction_start_s=2.5, half_face_velocities=False, directional_momentum=False, plic_gravity=False, curvature_start_s=2.5, flux_corrected_momentum=False, momentum_start_s=0., implicit_viscous_stress=False, dt_factor=1., viscous_theta=1.):
    if momentum_start_s not in (0., 1., 1.5, 2., 2.5) or (momentum_start_s and not flux_corrected_momentum):
        raise ValueError("the momentum switch requires flux correction at an existing observation time")
    if directional_momentum and flux_corrected_momentum:
        raise ValueError("directional donors and flux correction are separate PLIC momentum options")
    if reconstruction_start_s not in (1., 1.5, 2., 2.5):
        raise ValueError("switch reconstruction at an existing observation time")
    if curvature_start_s not in (1., 1.5, 2., 2.5):
        raise ValueError("switch curvature at an existing observation time")
    solver = make_hysing_solver(2, n, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True, pressure_preconditioner=pressure_preconditioner,
                                implicit_viscous_stress=implicit_viscous_stress, viscous_theta=viscous_theta,
                                exact_disc=exact_disc, half_face_velocities=half_face_velocities, directional_momentum=directional_momentum, plic_gravity=plic_gravity, flux_corrected_momentum=flux_corrected_momentum and momentum_start_s == 0.)
    initial_gas = float((1. - solver.alpha).sum()) * solver.dx * solver.dy
    for end in (1., 1.5, 2., 2.5):
        window(solver, end, dt_factor=dt_factor)
        if end == momentum_start_s:
            solver.tp.momentum_advection_scheme = "plic_fct"
        if end == reconstruction_start_s:
            solver.tp.plic_reconstruction = late_reconstruction
        if end == curvature_start_s:
            solver.tp.csf_curvature = late_curvature
    result = drainage(solver, reference_fields(checkout, n), late_dt_factor*dt_factor)
    if measure_overlap:
        result["geometric_overlap"] = geometric_overlap(solver.alpha, solver.dx, solver.dy, checkout, late_reconstruction)
    result["pressure_preconditioner"] = pressure_preconditioner
    result["curvature_start_s"] = curvature_start_s
    result["plic_gravity"] = plic_gravity
    result["flux_corrected_momentum"] = flux_corrected_momentum
    result["momentum_start_s"] = momentum_start_s
    result["directional_momentum"] = directional_momentum
    result["half_face_velocities"] = half_face_velocities
    result["reconstruction_start_s"] = reconstruction_start_s
    result["implicit_viscous_stress"] = implicit_viscous_stress
    result["viscous_theta"] = viscous_theta
    result["dt_factor"] = dt_factor
    result["total_steps"] = len(solver.history)
    result["initial_gas_m2"] = initial_gas
    result["exact_disc"] = exact_disc
    return result


def net_exports(run, face):
    windows = []
    for window_data in run["windows"]:
        faces = window_data[face]
        signed = np.subtract(faces["outgoing_m2"], faces["incoming_m2"])
        # Four physical segments, each 0.03125 m wide, on every comparison grid.
        windows.append(signed.sum(axis=0).reshape(4, -1).sum(axis=1))
    return np.stack(windows)


def report(runs):
    """Sum fine and coarse net exports on the same physical face intervals."""
    result = dict(runs=runs)
    for coarse, fine, key in ((16, 32, "fine_minus_coarse_net_export"),
                              (32, 64, "net_export_64_minus_32")):
        if coarse in runs and fine in runs:
            differences = {}
            for face in ("upper", "centre_side"):
                excess = net_exports(runs[fine], face) - net_exports(runs[coarse], face)
                differences[face] = dict(per_time_window_m2=excess.sum(axis=1).tolist(),
                                         per_spatial_segment_m2=excess.sum(axis=0).tolist(),
                                         time_by_segment_m2=excess.tolist())
            result[key] = differences
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lethe_checkout", type=Path)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(8, 16, 32, 64), default=[16, 32])
    parser.add_argument("--geometric-overlap", action="store_true", help="intersect the final PLIC field with the reference polygons")
    parser.add_argument("--late-dt-factor", type=float, default=1., help="fraction of the stable time step after 2.5 s")
    parser.add_argument("--late-curvature", choices=("divergence", "facet_normal", "oriented_facet", "component_facet", "adaptive_height", "height_fourth"), default="divergence")
    parser.add_argument("--curvature-start", choices=(1., 1.5, 2., 2.5), type=float, default=2.5,
                        help="switch curvature after this existing observation time (seconds)")
    parser.add_argument("--reconstruction-start", choices=(1., 1.5, 2., 2.5), type=float, default=2.5,
                        help="time of the PLIC change on the existing integration schedule (seconds)")
    parser.add_argument("--late-reconstruction", choices=("youngs", "elvira", "lvira"), default="youngs")
    parser.add_argument("--pressure-preconditioner", choices=("jacobi", "amg"), default="jacobi")
    parser.add_argument("--exact-disc", action="store_true", help="integrate the initial disk over each cell")
    parser.add_argument("--half-face-velocities", action="store_true", help="linearly reconstruct PLIC half-face speeds throughout")
    parser.add_argument("--directional-momentum", action="store_true", help="upwind opposing PLIC mass transfers separately")
    parser.add_argument("--plic-gravity-potential", action="store_true")
    parser.add_argument("--flux-corrected-momentum", action="store_true", help="apply bounded dual momentum flux corrections throughout")
    parser.add_argument("--momentum-start", choices=(0., 1., 1.5, 2., 2.5), type=float, default=0.,
                        help="activate flux-corrected momentum at this time in seconds")
    parser.add_argument("--implicit-viscosity", action="store_true", help="integrate the symmetric viscous stress by backward Euler")
    parser.add_argument("--dt-factor", type=float, default=1., help="scale the stable step throughout the run")
    parser.add_argument("--viscous-theta", type=float, default=1., help="implicit stress weight (0.5 for Crank–Nicolson)")
    args = parser.parse_args()
    if not (0. < args.late_dt_factor <= 1. and 0. < args.dt_factor <= 1.):
        parser.error("time step factors must lie in (0, 1]")
    runs = {n: run(n, args.lethe_checkout, args.late_curvature, args.late_reconstruction,
                   args.pressure_preconditioner, args.exact_disc, args.late_dt_factor, args.geometric_overlap,
                   args.reconstruction_start, args.half_face_velocities, args.directional_momentum, args.plic_gravity_potential, args.curvature_start, args.flux_corrected_momentum, args.momentum_start, implicit_viscous_stress=args.implicit_viscosity, dt_factor=args.dt_factor, viscous_theta=args.viscous_theta) for n in args.cpd}
    print(json.dumps(report(runs), indent=2, allow_nan=False))
