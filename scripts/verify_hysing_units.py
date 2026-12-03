"""Verify Hysing material and time scaling in a sealed rectangular projection run."""
import argparse
import json
import math
from pathlib import Path

import torch

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver, reflect_hysing_half_fields
from tensorfvm.twophase_gap.hysing_gate import bubble_metrics
from tensorfvm.verification.bubble_rise import plic_phase_covariance


def add_viscosity_arguments(parser):
    parser.add_argument("--harmonic-vertex", action="store_true", help="use harmonic vertex viscosity")
    parser.add_argument("--plic-vertex", action="store_true", help="integrate PLIC volume on shear vertices")
    parser.add_argument("--plic-normal", action="store_true", help="use PLIC centreline viscosity for normal stresses")
    parser.add_argument("--planar-shear", action="store_true", help="use square-grid planar shear viscosity")


def viscosity_options(parser, args):
    vertex = args.plic_vertex or args.planar_shear
    harmonic = args.harmonic_vertex or vertex
    if (harmonic or args.plic_normal) and not args.conservative_stress:
        parser.error("geometric and harmonic viscosity options require --conservative-stress")
    return dict(harmonic_vertex=harmonic, plic_vertex=vertex, plic_normal=args.plic_normal,
                planar_shear=args.planar_shear)


def observable_fields(solver):
    if getattr(solver, "hysing_symmetry_half_domain", False):
        alpha, _, v = reflect_hysing_half_fields(solver.alpha, solver.u, solver.v)
        return alpha, v
    return solver.alpha, solver.v


def gas_shape(solver, reconstruction):
    alpha = solver.alpha
    if getattr(solver, "hysing_symmetry_half_domain", False):
        alpha, _ = observable_fields(solver)
    covariance = plic_phase_covariance(1. - alpha, solver.dx, solver.dy, method=reconstruction)
    return dict(gas_variance_x=float(covariance[0, 0]), gas_covariance_xy=float(covariance[0, 1]),
                gas_variance_y=float(covariance[1, 1]),
                gas_axis_aspect=float(torch.sqrt(covariance[0, 0] / covariance[1, 1])))



def record_crossings(crossings, fields, solver, step):
    """Locate the first threshold crossing by component on the SI MAC grid."""
    for name, difference, tolerance, x_offset, y_offset in fields:
        if name in crossings:
            continue
        magnitude = difference.abs()
        if magnitude.max().item() < tolerance:
            continue
        row, column = divmod(magnitude.argmax().item(), difference.shape[1])
        crossings[name] = dict(step=step, time_s=solver.time, row=row, column=column,
                               x_m=(column+x_offset)*solver.dx, y_m=(row+y_offset)*solver.dy,
                               signed_si_minus_restored=difference[row,column].item(),
                               threshold=tolerance)


def compare(case_number, cpd, duration, vof_scheme, *, advect_material_slip=False, conservative_stress=False, harmonic_vertex=False, plic_vertex=False, plic_normal=False, planar_shear=False, curvature="divergence", reconstruction="youngs", exact_disc=False, mass_momentum=False, pressure_preconditioner="jacobi", stress_reconstruction=None, half_face_velocities=False, linear_face_flux=False, directional_momentum=False, reconstruct_counterflow=False, swept_mass_centroids=False, right_angle_sidewalls=False, plic_gravity=False, flux_corrected_momentum=False, unsplit_momentum=False, bound_throughflow=False, material_momentum=False, implicit_viscous_stress=False, viscous_theta=1., viscous_sdirk2=False, pressure_link_width=None, audit_fields=False, material_fraction_rms_floor=0., time_step_factor=1., symmetry_half_domain=False, plic_reflect_x_walls=False, material_right_symmetry=False, pressure_rtol=1e-10, continue_on_step_mismatch=False, unit_scales=None, relative_material_momentum=False, material_affine_background=False, pressure_parallel_paths=False,
            pressure_face_flux_matvec=False, audit_symmetry=False, pressure_link_energy_bound=None, solver_type=TwoPhaseSolver):
    symmetry_audit = None
    if audit_symmetry:
        if symmetry_half_domain:
            raise ValueError("reflection audit requires a full-tank trajectory")
        if __package__:
            from .hysing_reflection_audit import ReflectionAudit
        else:
            from hysing_reflection_audit import ReflectionAudit
        symmetry_audit = ReflectionAudit(duration)
    if not 0. < time_step_factor <= 1.:
        raise ValueError("time-step factor must lie in (0, 1]")
    solvers = [make_hysing_solver(case_number, cpd, vof_scheme, advect_material_slip=advect_material_slip, bubble_units=scaled and unit_scales is None, unit_scales=unit_scales if scaled else None, pressure_link_energy_bound=pressure_link_energy_bound, material_affine_background=material_affine_background, relative_material_momentum=relative_material_momentum, pressure_rtol=pressure_rtol, material_right_symmetry=material_right_symmetry, plic_reflect_x_walls=plic_reflect_x_walls, symmetry_half_domain=symmetry_half_domain, pressure_link_width=pressure_link_width, pressure_parallel_paths=pressure_parallel_paths, pressure_face_flux_matvec=pressure_face_flux_matvec, material_fraction_rms_floor=material_fraction_rms_floor,
                                  conservative_stress=conservative_stress, harmonic_vertex=harmonic_vertex, plic_vertex=plic_vertex, plic_normal=plic_normal, planar_shear=planar_shear, curvature=curvature, reconstruction=reconstruction, exact_disc=exact_disc, mass_momentum=mass_momentum,
                                  pressure_preconditioner=pressure_preconditioner, stress_reconstruction=stress_reconstruction, half_face_velocities=half_face_velocities, linear_face_flux=linear_face_flux, directional_momentum=directional_momentum, reconstruct_counterflow=reconstruct_counterflow, swept_mass_centroids=swept_mass_centroids, right_angle_sidewalls=right_angle_sidewalls, plic_gravity=plic_gravity, flux_corrected_momentum=flux_corrected_momentum, unsplit_momentum=unsplit_momentum, bound_throughflow=bound_throughflow, material_momentum=material_momentum, implicit_viscous_stress=implicit_viscous_stress, viscous_theta=viscous_theta, viscous_sdirk2=viscous_sdirk2,
                                  solver_type=solver_type)
               for scaled in (False, True)]
    si, scaled = solvers
    diameter = 0.5
    initial_shape = gas_shape(si, reconstruction) if vof_scheme == "plic" else None
    gravity_speed = math.sqrt(si.tp.gravity * diameter)
    scales = unit_scales or HysingUnitScales(diameter, gravity_speed, si.tp.rho_liquid)
    length, speed = scales.length_m, scales.velocity_m_s
    clock = length / speed
    pressure_scale = scales.density_kg_m3 * speed**2
    if symmetry_audit is not None:
        symmetry_audit.observe(si, scaled, speed, pressure_scale)
    viscosity_scale = si.tp.rho_liquid * gravity_speed * diameter
    errors = dict(alpha=0., velocity_m_s=0., pressure_Pa=0.)
    gas_initial = (1.-si.alpha).sum().item()
    max_gas_volume_drift = 0.
    crossings = {}
    first_alpha_mismatch = None
    step_mismatch = None
    steps = 0
    while si.time < duration:
        stable = si.stable_time_step()
        dt = min(time_step_factor*stable, duration-si.time)
        converted_step = scaled.stable_time_step() * clock
        if not math.isclose(stable, converted_step, rel_tol=1e-7):
            if step_mismatch is None:
                step_mismatch = dict(next_step=steps+1, time_s=si.time, si_step_s=stable,
                                     converted_step_s=converted_step)
            if not continue_on_step_mismatch:
                break
        if step_mismatch is not None:
            # Keep the first mismatch as a failed gate. Advance both solutions
            # within their own stability bounds to measure subsequent drift.
            dt = min(dt, time_step_factor*converted_step)
        si.step(dt)
        scaled.step(dt/clock)
        if symmetry_audit is not None:
            symmetry_audit.observe(si, scaled, speed, pressure_scale)
        for solver in solvers:
            gas = (1.-solver.alpha).sum().item()
            max_gas_volume_drift = max(max_gas_volume_drift, abs(gas/gas_initial-1.))
            if not solver.cg_diagnostics["converged"]:
                raise AssertionError("projection did not converge")
            for normal in (solver.u[:, [0, -1]], solver.v[[0, -1], :]):
                torch.testing.assert_close(normal, torch.zeros_like(normal), atol=0., rtol=0.)
        for key, difference in (("alpha", si.alpha-scaled.alpha), ("velocity_m_s", si.u-speed*scaled.u),
                                ("velocity_m_s", si.v-speed*scaled.v), ("pressure_Pa", si.p-pressure_scale*scaled.p)):
            errors[key] = max(errors[key], difference.abs().max().item())
            if not torch.isfinite(difference).all():
                raise AssertionError(f"nonfinite {key}")
        if audit_fields:
            pressure_error = si.p - pressure_scale*scaled.p
            record_crossings(crossings, (
                ("alpha", si.alpha-scaled.alpha, 1e-8, .5, .5),
                ("u_m_s", si.u-speed*scaled.u, 1e-7, 0., .5),
                ("v_m_s", si.v-speed*scaled.v, 1e-7, .5, 0.),
                ("p_Pa", pressure_error, 1e-3, .5, .5),
                ("mean_free_p_Pa", pressure_error-pressure_error.mean(), 1e-3, .5, .5),
            ), si, steps+1)
        alpha_error = (si.alpha-scaled.alpha).abs()
        if first_alpha_mismatch is None and alpha_error.max().item() >= 1e-8:
            row, col = divmod(alpha_error.argmax().item(), si.nx)
            first_alpha_mismatch = dict(step=steps+1, time_s=si.time, row=row, column=col,
                                        si_liquid_fraction=si.alpha[row, col].item(),
                                        scaled_liquid_fraction=scaled.alpha[row, col].item())
        steps += 1
    passed = (step_mismatch is None and errors["alpha"] < 1e-8
              and errors["velocity_m_s"] < 1e-7 and errors["pressure_Pa"] < 1e-3)
    if vof_scheme == "plic":
        passed = passed and max_gas_volume_drift < 1e-9
    alpha, v = observable_fields(si)
    metrics = bubble_metrics(alpha, si.dx, si.dy, vertical_face_velocity=v)
    alpha, v = observable_fields(scaled)
    scaled_metrics = bubble_metrics(alpha, scaled.dx, scaled.dy, vertical_face_velocity=v)
    observable_scales = {"volume": length**2, "xc": length, "yc": length,
                         "rise_velocity": speed, "circularity": 1.}
    observable_units = {"volume": "m²", "xc": "m", "yc": "m", "rise_velocity": "m/s", "circularity": "1"}
    if initial_shape is not None:
        metrics.update(gas_shape(si, reconstruction))
        scaled_metrics.update(gas_shape(scaled, reconstruction))
        for key in initial_shape:
            is_aspect = key == "gas_axis_aspect"
            observable_scales[key] = 1. if is_aspect else length**2
            observable_units[key] = "1" if is_aspect else "m²"
    tolerance_units = {"m²": diameter**2, "m": diameter, "m/s": gravity_speed, "1": 1.}
    observations = {}
    for key, factor in observable_scales.items():
        native, dimensionless = metrics[key], scaled_metrics[key]
        restored = dimensionless * factor
        value_key = "scaled_units" if unit_scales is not None else "bubble_units"
        observations[key] = dict(unit=observable_units[key], si=native, **{value_key: dimensionless},
                                 scale_to_si=factor, absolute_difference=abs(native - restored))
        passed = passed and math.isclose(native, restored, rel_tol=1e-7, abs_tol=1e-9 * tolerance_units[observable_units[key]])
    geometry = {} if initial_shape is None else {"initial_plic_gas_shape_si": initial_shape}
    if symmetry_audit is not None:
        geometry["reflection_error"] = symmetry_audit.result()
    if audit_fields:
        geometry["first_field_crossings"] = {key: crossings.get(key) for key in
                                             ("alpha", "u_m_s", "v_m_s", "p_Pa", "mean_free_p_Pa")}
    clock_key = "time_scaled_units" if unit_scales is not None else "time_bubble_units"
    if unit_scales is not None:
        geometry["unit_scales"] = vars(unit_scales)
    return dict(**geometry, passed=passed, case=case_number, cells_per_diameter=cpd, time_s=si.time, **{clock_key: scaled.time},
                final_observables=observations, requested_duration_s=duration, first_stable_step_mismatch=step_mismatch,
                steps=steps, max_relative_gas_volume_drift=max_gas_volume_drift, first_alpha_mismatch=first_alpha_mismatch, reynolds=viscosity_scale/si.tp.mu_liquid,
                eotvos=si.tp.rho_liquid*si.tp.gravity*diameter**2/si.tp.sigma, max_conversion_errors=errors,
                final_gas_rise_velocity_m_s=metrics["rise_velocity"], final_centroid_y_m=metrics["yc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--advect-material-slip", action="store_true", help="carry accepted phase slip across material momentum steps")
    parser.add_argument("--material-affine-background", action="store_true", help="remove a common velocity gradient from the phase slip fit")
    parser.add_argument("--relative-material-momentum", action="store_true", help="transport momentum increments in the receiving face frame")
    parser.add_argument("--pressure-link-energy-bound",type=float,help="bound the largest projected kinetic-energy ratio")
    parser.add_argument("--unit-scales", nargs=3, type=float, metavar=("L_M","U_M_S","RHO_KG_M3"),
                        help="SI values of one computational length, velocity and density unit")
    parser.add_argument("--cases", type=int, nargs="+", choices=(1, 2), default=[1, 2],
                        help="Hysing material cases to compare")
    parser.add_argument("--cells-per-diameter", type=int, nargs="+", default=[8, 16],
                        help="initial bubble resolutions for the paired integrations")
    parser.add_argument("--check-against", type=Path, help="compare the complete report against an archived run")
    parser.add_argument("--material-fraction-rms-floor", type=float, default=0., help="regularize the fit of material slip velocities using gas mass-fraction contrast")
    parser.add_argument("--audit-symmetry", action="store_true", help="measure the reflection parity of full-tank conversion errors")
    parser.add_argument("--audit-fields", action="store_true", help="locate first field threshold crossings in SI coordinates")
    parser.add_argument("--pressure-rtol", type=float, default=1e-10, help="pressure PCG relative residual tolerance")
    parser.add_argument("--continue-on-step-mismatch", action="store_true", help="retain failed step gate and continue using the smaller physical step")
    parser.add_argument("--material-right-symmetry", action="store_true", help="mirror material transport at the right symmetry plane")
    parser.add_argument("--plic-reflect-x-walls", action="store_true", help="use local even scalar ghosts at both closed x walls")
    parser.add_argument("--symmetry-half-domain", action="store_true", help="advance the left half-tank and reflect whole-bubble observables")
    parser.add_argument("--time-step-factor", type=float, default=1., help="fraction of the stable step used in both unit systems")
    parser.add_argument("--duration", type=float, default=.1, help="end time in seconds")
    parser.add_argument("--vof-scheme", choices=("donor_cell", "upwind", "plic"), default="donor_cell")
    parser.add_argument("--conservative-stress", action="store_true")
    parser.add_argument("--pressure-face-flux-matvec", action="store_true", help="assemble sealed pressure residuals from face jumps")
    parser.add_argument("--parallel-paths", action="store_true", help="integrate pressure mobility across each finite strip")
    parser.add_argument("--pressure-link-width", type=float, help="PLIC strip width in cells (0 to 1); omit for arithmetic density")
    parser.add_argument("--curvature", choices=("divergence", "height_function", "adaptive_height", "facet_normal", "oriented_facet", "component_facet", "height_facet", "height_fourth", "height_variational", "height_parabola", "height_bracketed", "height_weighted_parabola"), default="divergence")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira", "lvira"), default="youngs")
    parser.add_argument("--exact-disc", action="store_true", help="use disk/cell intersections at initialization")
    parser.add_argument("--mass-momentum", action="store_true", help="advect momentum with the PLIC mass flux")
    parser.add_argument("--pressure-preconditioner", choices=("jacobi", "amg"), default="jacobi")
    add_viscosity_arguments(parser)
    parser.add_argument("--stress-reconstruction", choices=("youngs", "elvira", "lvira"))
    parser.add_argument("--linear-face-flux", action="store_true", help="integrate affine PLIC face velocities")
    parser.add_argument("--half-face-velocities", action="store_true", help="linearly reconstruct PLIC half-face speeds")
    parser.add_argument("--swept-mass-centroids", action="store_true", help="use phase-weighted swept donor locations")
    parser.add_argument("--reconstruct-counterflow", action="store_true", help="use limited slopes for opposed momentum transfers")
    parser.add_argument("--directional-momentum", action="store_true", help="upwind positive and negative PLIC mass separately")
    parser.add_argument("--right-angle-sidewalls", action="store_true", help="reflect phase at left and right walls for balanced CSF")
    parser.add_argument("--plic-gravity-potential", action="store_true")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--material-momentum", action="store_true", help="advect fitted phase velocities with separate PLIC transfers")
    transport.add_argument("--bound-throughflow", action="store_true", help="include received momentum in overdrawn unsplit donors")
    transport.add_argument("--unsplit-momentum", action="store_true", help="limit PLIC dual momentum fluxes jointly in both directions")
    transport.add_argument("--flux-corrected-momentum", action="store_true", help="limit shared staggered momentum flux corrections on PLIC sweeps")
    parser.add_argument("--implicit-viscosity", action="store_true", help="use backward Euler for the full viscous stress")
    parser.add_argument("--viscous-theta", type=float, default=1., help="implicit fraction of the viscous stress")
    parser.add_argument("--sdirk2", action="store_true")
    args = parser.parse_args()
    if min(args.cells_per_diameter) < 1:
        parser.error("cells per diameter must be positive")
    unit_scales = HysingUnitScales(*args.unit_scales) if args.unit_scales else None
    viscosity = viscosity_options(parser, args)
    if args.material_affine_background and not args.material_momentum:
        parser.error("--material-affine-background requires --material-momentum")
    if args.relative_material_momentum and not args.material_momentum:
        parser.error("--relative-material-momentum requires --material-momentum")
    if (args.mass_momentum or args.flux_corrected_momentum or args.unsplit_momentum or args.bound_throughflow or args.material_momentum) and args.vof_scheme != "plic":
        parser.error("PLIC momentum transport requires --vof-scheme plic")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    runs = [compare(case, n, args.duration, args.vof_scheme, advect_material_slip=args.advect_material_slip, conservative_stress=args.conservative_stress, **viscosity,
                    unit_scales=unit_scales, pressure_link_energy_bound=args.pressure_link_energy_bound, material_affine_background=args.material_affine_background, relative_material_momentum=args.relative_material_momentum, pressure_rtol=args.pressure_rtol, continue_on_step_mismatch=args.continue_on_step_mismatch,
                    material_right_symmetry=args.material_right_symmetry, plic_reflect_x_walls=args.plic_reflect_x_walls, symmetry_half_domain=args.symmetry_half_domain, time_step_factor=args.time_step_factor, audit_fields=args.audit_fields, audit_symmetry=args.audit_symmetry, pressure_link_width=args.pressure_link_width, pressure_parallel_paths=args.parallel_paths, pressure_face_flux_matvec=args.pressure_face_flux_matvec, material_fraction_rms_floor=args.material_fraction_rms_floor, curvature=args.curvature, reconstruction=args.reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum,
                    pressure_preconditioner=args.pressure_preconditioner, stress_reconstruction=args.stress_reconstruction, half_face_velocities=args.half_face_velocities, linear_face_flux=args.linear_face_flux, directional_momentum=args.directional_momentum, reconstruct_counterflow=args.reconstruct_counterflow, swept_mass_centroids=args.swept_mass_centroids, right_angle_sidewalls=args.right_angle_sidewalls, plic_gravity=args.plic_gravity_potential, unsplit_momentum=args.unsplit_momentum, bound_throughflow=args.bound_throughflow, material_momentum=args.material_momentum, flux_corrected_momentum=args.flux_corrected_momentum, implicit_viscous_stress=args.implicit_viscosity or args.sdirk2, viscous_theta=args.viscous_theta, viscous_sdirk2=args.sdirk2) for case in args.cases for n in args.cells_per_diameter]
    passed = all(row["passed"] for row in runs)
    report = dict(viscous_sdirk2=args.sdirk2, viscous_theta=args.viscous_theta, implicit_viscous_stress=args.implicit_viscosity or args.sdirk2, unsplit_momentum=args.unsplit_momentum, bound_throughflow=args.bound_throughflow, material_momentum=args.material_momentum, flux_corrected_momentum=args.flux_corrected_momentum, plic_gravity=args.plic_gravity_potential, right_angle_sidewalls=args.right_angle_sidewalls, directional_momentum=args.directional_momentum, reconstruct_counterflow=args.reconstruct_counterflow, swept_mass_centroids=args.swept_mass_centroids, half_face_velocities=args.half_face_velocities, linear_face_flux=args.linear_face_flux, stress_reconstruction=args.stress_reconstruction, vof_scheme=args.vof_scheme, curvature=args.curvature, pressure_preconditioner=args.pressure_preconditioner,
                  conservative_stress=args.conservative_stress, **viscosity, reconstruction=args.reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum, runs=runs, passed=passed)
    if args.advect_material_slip:
        report["advect_material_slip"] = True
    if args.pressure_face_flux_matvec:
        report["pressure_face_flux_matvec"] = True
    if args.pressure_link_energy_bound is not None:
        report["pressure_link_energy_bound"] = args.pressure_link_energy_bound
    if args.parallel_paths:
        report["pressure_parallel_paths"] = True
    if args.pressure_link_width is not None:
        report["pressure_link_width"] = args.pressure_link_width
    if args.pressure_rtol != 1e-10:
        report["pressure_rtol"] = args.pressure_rtol
    if args.continue_on_step_mismatch:
        report["continue_on_step_mismatch"] = True
    if args.material_right_symmetry:
        report["material_right_symmetry"] = True
    if args.plic_reflect_x_walls:
        report["plic_reflect_x_walls"] = True
    if args.symmetry_half_domain:
        report["symmetry_half_domain"] = True
    if args.time_step_factor != 1.:
        report["time_step_factor"] = args.time_step_factor
    if args.material_affine_background:
        report["material_affine_background"] = True
    if args.relative_material_momentum:
        report["relative_material_momentum"] = True
    if args.material_fraction_rms_floor:
        report["material_fraction_rms_floor"] = args.material_fraction_rms_floor
    if args.check_against:
        from check_hysing_centroid_feedback import compare as compare_archive
        compare_archive(report, json.loads(args.check_against.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
