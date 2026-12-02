"""Compare the signed mode of a horizontal wave to capillary-gravity dispersion."""
import argparse
from dataclasses import asdict, replace
import json
import math

from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, run_capillary_wave


def measure(nx, ny, gravity, sigma, periods, *, step_envelope=False, viscous_stress="component", sealed_lid=False, momentum_transport="none", cfl=.2, inviscid=False, pressure_preconditioner="jacobi", depth=.5, height=1., amplitude=.005, vof_scheme="upwind", atmospheric_plic_compression=False, curvature="adaptive_height", right_angle_sidewalls=False):
    c = CapillaryWaveConfig(viscous_stress=viscous_stress, sealed_lid=sealed_lid, momentum_transport=momentum_transport, cfl=cfl, pressure_preconditioner=pressure_preconditioner, nx=nx, ny=ny, h=depth, H=height, amplitude=amplitude, vof_scheme=vof_scheme, atmospheric_plic_compression=atmospheric_plic_compression, n_periods=periods, g=gravity, sigma=sigma, curvature=curvature, right_angle_sidewalls=right_angle_sidewalls)
    if inviscid:
        c = replace(c, nu=0., mu_liquid=0., mu_gas=0.)
    row = run_capillary_wave(c, step_envelope=step_envelope)
    omega = row["frequency_analytical"]
    measured = row["frequency_measured"]
    mode = row["signed_mode_samples_s_m"]
    extra_observations = {k: row[k] for k in ("step_damping_per_s", "step_envelope_peaks_s_m",
                                      "rigid_lid_omega_squared_s2", "rigid_lid_relative_frequency_error") if k in row}
    return dict(**extra_observations, config=asdict(c), energy_history=row["energy_history"], k_dy=math.tau/c.wavelength*c.H/c.ny,
                initial_mode_m=mode[0][1], final_mode_m=mode[-1][1],
                max_sampled_relative_liquid_area_drift=row["max_sampled_relative_liquid_area_drift"],
                steps=row["n_steps"], final_time_s=row["final_time"], signed_mode_samples_s_m=mode,
                crossings_s=row["zero_crossings_s"], measured_omega_rad_s=measured, analytic_omega_rad_s=omega,
                relative_frequency_error=measured/omega-1. if measured is not None else None,
                measured_damping_per_s=row["damping_rate_measured"], analytic_damping_per_s=row["damping_rate_analytical"],
                envelope_peaks_s_m=row["envelope_peaks_s_m"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ny", nargs="+", type=int, default=[30, 120])
    parser.add_argument("--nx", type=int, default=20)
    parser.add_argument("--periods", type=float, default=3.)
    parser.add_argument("--curvature", choices=("adaptive_height","height_fourth","graph_height","graph_variational"), default="adaptive_height")
    parser.add_argument("--right-angle-sidewalls", action="store_true")
    parser.add_argument("--pure-capillary", action="store_true", help="measure only the zero-gravity branch")
    parser.add_argument("--amplitude", type=float, default=.005, help="initial cosine amplitude in metres")
    parser.add_argument("--vof-scheme", choices=("upwind","donor_cell","plic"), default="upwind")
    parser.add_argument("--atmospheric-plic-compression", action="store_true")
    parser.add_argument("--pressure-preconditioner", choices=("jacobi", "amg"), default="jacobi")
    parser.add_argument("--inviscid", action="store_true", help="set both phase viscosities to zero for a decay control")
    parser.add_argument("--cfl", type=float, default=.2, help="wave and advective time-step Courant limit")
    parser.add_argument("--sealed-lid", action="store_true", help="use the closed rectangular tank with a zero-mean pressure correction")
    parser.add_argument("--momentum-transport", choices=("none", "upwind", "limited2", "plic_mass", "plic_fct"), default="none")
    parser.add_argument("--viscous-stress", choices=("component", "conservative", "harmonic"), default="component")
    parser.add_argument("--step-envelope", action="store_true", help="also fit the envelope using mode heights from every solver step")
    args = parser.parse_args()
    if min(args.ny) < 2 or args.nx < 2 or not math.isfinite(args.periods) or args.periods <= 0.:
        parser.error("positive finite duration and at least two cells per axis are required")
    if not math.isfinite(args.amplitude) or args.amplitude <= 0.:
        parser.error("use a positive finite amplitude")
    options = dict(step_envelope=args.step_envelope, viscous_stress=args.viscous_stress, sealed_lid=args.sealed_lid, momentum_transport=args.momentum_transport, cfl=args.cfl, inviscid=args.inviscid, pressure_preconditioner=args.pressure_preconditioner, atmospheric_plic_compression=args.atmospheric_plic_compression, vof_scheme=args.vof_scheme, amplitude=args.amplitude, curvature=args.curvature, right_angle_sidewalls=args.right_angle_sidewalls)
    forces = ((0., .074),) if args.pure_capillary else ((9.81, .074), (9.81, 0.), (0., .074))
    result = dict(runs=[measure(args.nx, n, g, sigma, args.periods, **options) for n in args.ny for g, sigma in forces])
    if not args.pure_capillary:
        result["five_period_depth_controls"] = [measure(20, 30, 9.81, .074, 5., depth=h, height=2.*h, **options)
                                                for h in (.5, .05)]
    print(json.dumps(result, indent=2, allow_nan=False))
