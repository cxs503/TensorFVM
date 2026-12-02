"""Compare sealed capillary waves to finite-depth, two-density interfacial dispersion."""
import argparse
import json
import math

from tensorfvm.vof_free_surface_verification import CapillaryWaveConfig, run_capillary_wave


def compare(nx, density_ratio, periods=3.):
    c = CapillaryWaveConfig(nx=nx, ny=nx, L=.1, H=.1, h=.04, amplitude=.0005,
                            rho_gas=1000./density_ratio, g=0., nu=0., mu_gas=0., n_periods=periods,
                            sealed_lid=True, curvature="graph_height", vof_scheme="plic",
                            momentum_transport="plic_fct", right_angle_sidewalls=True, pressure_preconditioner="amg")
    r = run_capillary_wave(c, step_envelope=True)
    return dict(cells_per_axis=nx, lower_depth_m=c.h, upper_depth_m=c.H-c.h,
                wavelength_m=c.wavelength, amplitude_m=c.amplitude, sigma_N_m=c.sigma,
                density_ratio=density_ratio, steps=r["n_steps"], crossings_s=r["zero_crossings_s"],
                two_layer_omega_rad_s=math.sqrt(r["rigid_lid_omega_squared_s2"]),
                one_layer_omega_rad_s=r["frequency_analytical"], measured_omega_rad_s=r["frequency_measured"],
                two_layer_relative_error=r["rigid_lid_relative_frequency_error"],
                max_sampled_relative_area_drift=r["max_sampled_relative_liquid_area_drift"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=(20, 40))
    parser.add_argument("--density-ratio", nargs="+", type=float, default=(2., 10., 1000.))
    args = parser.parse_args()
    print(json.dumps([compare(n, ratio) for n in args.cells for ratio in args.density_ratio],
                     indent=2, allow_nan=False))
