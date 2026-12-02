"""Verify Hysing material and time scaling in a sealed rectangular projection run."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_gate import HysingCase, bubble_metrics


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


def make_hysing_solver(case_number, cpd, vof_scheme, *, bubble_units=False, conservative_stress=False, harmonic_vertex=False, plic_vertex=False, plic_normal=False, planar_shear=False,
                       curvature="divergence", record_plic_fluxes=False, reconstruction="youngs", exact_disc=False,
                       mass_momentum=False, solver_type=TwoPhaseSolver, pressure_preconditioner="jacobi", stress_reconstruction=None, half_face_velocities=False, directional_momentum=False, right_angle_sidewalls=False, plic_gravity=False, flux_corrected_momentum=False):
    if case_number not in (1, 2):
        raise ValueError("Hysing case must be 1 or 2")
    # Hysing et al. 2009, Table I, DOI 10.1002/fld.1934. The common scales
    # are bubble diameter, liquid density, and the gravity velocity sqrt(gD).
    diameter, gravity, liquid_density, liquid_viscosity = .5, .98, 1000., 10.
    gas_density, gas_viscosity, sigma = (100., 1., 24.5) if case_number == 1 else (1., .1, 1.96)
    speed = math.sqrt(gravity*diameter)
    length, density, velocity = (diameter, liquid_density, speed) if bubble_units else (1., 1., 1.)
    mesh = GridConfig(nx=2*cpd, ny=4*cpd, length=1/length, height=2/length)
    scheme = "plic_mass" if mass_momentum else "upwind"
    if flux_corrected_momentum:
        scheme = "plic_fct"
    config = TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True, hysing_walls=True,
        conservative_viscous_stress=conservative_stress, harmonic_vertex_viscosity=harmonic_vertex or plic_vertex or planar_shear,
        plic_vertex_fraction=plic_vertex or planar_shear, planar_shear_viscosity=planar_shear, plic_normal_viscosity=plic_normal, csf_curvature=curvature,
        momentum_advection_scheme=scheme,
        record_plic_fluxes=record_plic_fluxes, plic_reconstruction=reconstruction, plic_half_face_velocities=half_face_velocities,
        directional_plic_momentum=directional_momentum, csf_right_angle_sidewalls=right_angle_sidewalls, plic_gravity_potential=plic_gravity,
        pressure_preconditioner=pressure_preconditioner, stress_reconstruction=stress_reconstruction,
        rho_liquid=liquid_density/density, rho_gas=gas_density/density,
        mu_liquid=liquid_viscosity/(density*velocity*length),
        mu_gas=gas_viscosity/(density*velocity*length), sigma=sigma/(density*velocity**2*length),
        gravity=gravity*length/velocity**2, surface_tension=True, momentum_advection=True, vof_scheme=vof_scheme)
    solver = solver_type(mesh, config)
    geometry = HysingCase(domain_width=mesh.length, domain_height=mesh.height,
                          diameter=diameter/length, start_y=.5/length)
    solver.set_alpha(geometry.initial_alpha(mesh.nx, mesh.ny, solver.dx, solver.dy, subcell=None if exact_disc else 4))
    return solver


def compare(case_number, cpd, duration, vof_scheme, *, conservative_stress=False, harmonic_vertex=False, plic_vertex=False, plic_normal=False, planar_shear=False, curvature="divergence", reconstruction="youngs", exact_disc=False, mass_momentum=False, pressure_preconditioner="jacobi", stress_reconstruction=None, half_face_velocities=False, directional_momentum=False, right_angle_sidewalls=False, plic_gravity=False, flux_corrected_momentum=False):
    solvers = [make_hysing_solver(case_number, cpd, vof_scheme, bubble_units=scaled,
                                  conservative_stress=conservative_stress, harmonic_vertex=harmonic_vertex, plic_vertex=plic_vertex, plic_normal=plic_normal, planar_shear=planar_shear, curvature=curvature, reconstruction=reconstruction, exact_disc=exact_disc, mass_momentum=mass_momentum,
                                  pressure_preconditioner=pressure_preconditioner, stress_reconstruction=stress_reconstruction, half_face_velocities=half_face_velocities, directional_momentum=directional_momentum, right_angle_sidewalls=right_angle_sidewalls, plic_gravity=plic_gravity, flux_corrected_momentum=flux_corrected_momentum)
               for scaled in (False, True)]
    si, scaled = solvers
    diameter = 0.5
    speed = math.sqrt(si.tp.gravity * diameter)
    clock = diameter / speed
    pressure_scale = si.tp.rho_liquid * speed**2
    viscosity_scale = si.tp.rho_liquid * speed * diameter
    errors = dict(alpha=0., velocity_m_s=0., pressure_Pa=0.)
    gas_initial = (1.-si.alpha).sum().item()
    max_gas_volume_drift = 0.
    first_alpha_mismatch = None
    step_mismatch = None
    steps = 0
    while si.time < duration:
        stable = si.stable_time_step()
        dt = min(stable, duration-si.time)
        converted_step = scaled.stable_time_step() * clock
        if not math.isclose(stable, converted_step, rel_tol=1e-7):
            step_mismatch = dict(next_step=steps+1, time_s=si.time, si_step_s=stable,
                                 converted_step_s=converted_step)
            break
        si.step(dt)
        scaled.step(dt/clock)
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
    metrics = bubble_metrics(si.alpha, si.dx, si.dy, vertical_face_velocity=si.v)
    return dict(passed=passed, case=case_number, cells_per_diameter=cpd, time_s=si.time, time_bubble_units=scaled.time,
                requested_duration_s=duration, first_stable_step_mismatch=step_mismatch,
                steps=steps, max_relative_gas_volume_drift=max_gas_volume_drift, first_alpha_mismatch=first_alpha_mismatch, reynolds=viscosity_scale/si.tp.mu_liquid,
                eotvos=si.tp.rho_liquid*si.tp.gravity*diameter**2/si.tp.sigma, max_conversion_errors=errors,
                final_gas_rise_velocity_m_s=metrics["rise_velocity"], final_centroid_y_m=metrics["yc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=.1, help="end time in seconds")
    parser.add_argument("--vof-scheme", choices=("donor_cell", "upwind", "plic"), default="donor_cell")
    parser.add_argument("--conservative-stress", action="store_true")
    parser.add_argument("--curvature", choices=("divergence", "height_function", "adaptive_height", "facet_normal", "height_facet", "height_fourth"), default="divergence")
    parser.add_argument("--reconstruction", choices=("youngs", "elvira", "lvira"), default="youngs")
    parser.add_argument("--exact-disc", action="store_true", help="use disk/cell intersections at initialization")
    parser.add_argument("--mass-momentum", action="store_true", help="advect momentum with the PLIC mass flux")
    parser.add_argument("--pressure-preconditioner", choices=("jacobi", "amg"), default="jacobi")
    add_viscosity_arguments(parser)
    parser.add_argument("--stress-reconstruction", choices=("youngs", "elvira", "lvira"))
    parser.add_argument("--half-face-velocities", action="store_true", help="linearly reconstruct PLIC half-face speeds")
    parser.add_argument("--directional-momentum", action="store_true", help="upwind positive and negative PLIC mass separately")
    parser.add_argument("--right-angle-sidewalls", action="store_true", help="reflect phase at left and right walls for balanced CSF")
    parser.add_argument("--plic-gravity-potential", action="store_true")
    parser.add_argument("--flux-corrected-momentum", action="store_true", help="limit shared staggered momentum flux corrections on PLIC sweeps")
    args = parser.parse_args()
    viscosity = viscosity_options(parser, args)
    if (args.mass_momentum or args.flux_corrected_momentum) and args.vof_scheme != "plic":
        parser.error("PLIC momentum transport requires --vof-scheme plic")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    runs = [compare(case, n, args.duration, args.vof_scheme, conservative_stress=args.conservative_stress, **viscosity,
                    curvature=args.curvature, reconstruction=args.reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum,
                    pressure_preconditioner=args.pressure_preconditioner, stress_reconstruction=args.stress_reconstruction, half_face_velocities=args.half_face_velocities, directional_momentum=args.directional_momentum, right_angle_sidewalls=args.right_angle_sidewalls, plic_gravity=args.plic_gravity_potential, flux_corrected_momentum=args.flux_corrected_momentum) for case in (1, 2) for n in (8, 16)]
    passed = all(row["passed"] for row in runs)
    report = dict(flux_corrected_momentum=args.flux_corrected_momentum, plic_gravity=args.plic_gravity_potential, right_angle_sidewalls=args.right_angle_sidewalls, directional_momentum=args.directional_momentum, half_face_velocities=args.half_face_velocities, stress_reconstruction=args.stress_reconstruction, vof_scheme=args.vof_scheme, curvature=args.curvature, pressure_preconditioner=args.pressure_preconditioner,
                  conservative_stress=args.conservative_stress, **viscosity, reconstruction=args.reconstruction, exact_disc=args.exact_disc, mass_momentum=args.mass_momentum, runs=runs, passed=passed)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
