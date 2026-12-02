"""Compare the signed mode of a horizontal wave to capillary-gravity dispersion."""
import argparse
from dataclasses import asdict
import json
import math

from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, run_capillary_wave


def measure(nx, ny, gravity, sigma, periods, *, depth=.5, height=1.):
    c = CapillaryWaveConfig(nx=nx, ny=ny, h=depth, H=height, n_periods=periods, g=gravity, sigma=sigma)
    row = run_capillary_wave(c)
    omega = row["frequency_analytical"]
    measured = row["frequency_measured"]
    mode = row["signed_mode_samples_s_m"]
    return dict(config=asdict(c), k_dy=math.tau/c.wavelength*c.H/c.ny,
                initial_mode_m=mode[0][1], final_mode_m=mode[-1][1],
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
    args = parser.parse_args()
    if min(args.ny) < 2 or args.nx < 2 or not math.isfinite(args.periods) or args.periods <= 0.:
        parser.error("positive finite duration and at least two cells per axis are required")
    result = dict(runs=[measure(args.nx, n, g, sigma, args.periods) for n in args.ny
                        for g, sigma in ((9.81, .074), (9.81, 0.), (0., .074))])
    result["five_period_depth_controls"] = [measure(20, 30, 9.81, .074, 5., depth=h, height=2.*h)
                                            for h in (.5, .05)]
    print(json.dumps(result, indent=2, allow_nan=False))
