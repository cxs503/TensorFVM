"""One-step finite-volume reference for tangential momentum in opposed parallel streams."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.vof_plic import advect_plic


def measure(ratio, axis, mixed_face, *, flux_corrected=False, linear_face_flux=False, smooth=False, n=16, reconstruct_counterflow=False, swept_mass_centroids=False):
    config = TwoPhaseConfig(enabled=True, rho_liquid=ratio, rho_gas=1., top_atmosphere=False,
                            sealed_pressure_gauge=True, hysing_walls=True, vof_scheme="plic",
                            momentum_advection=True, momentum_advection_scheme="plic_fct" if flux_corrected else "plic_mass",
                            plic_half_face_velocities=not linear_face_flux, plic_linear_face_flux=linear_face_flux,
                            directional_plic_momentum=True)
    solver = TwoPhaseSolver(GridConfig(nx=n, ny=n, length=1., height=1.), config)
    alpha = torch.ones_like(solver.alpha)
    pulse = alpha.new_zeros(n)
    if smooth:
        k = 2*math.pi
        phase = (torch.arange(n, dtype=alpha.dtype) + .5)*(k/n)
        amplitude = .4*math.sin(.5*k/n)/(.5*k/n)
        pulse = .5 + amplitude*phase.sin()
    else:
        pulse[n//3:2*n//3] = 1.
    tangential = pulse[:, None].expand(n, n+1)
    across = tangential[..., None].expand(n, n+1, 2)
    normal = alpha.new_ones((n+1, n, 2))
    if mixed_face:
        # Uniform density, both streams cross each individual normal face.
        normal[..., 1] = -1.
        rho_plus = rho_minus = ratio
    else:
        # Pure liquid forward and pure gas backward in alternate columns.
        # Each tangential dual cell has half its width in each material.
        alpha[:, 1::2] = 0.
        normal[:, 1::2, :] = -1.
        rho_plus, rho_minus = ratio, 1.
    u, v, order = across, normal, "yx"
    if axis == "x":
        u, v, alpha, order = normal.transpose(0, 1), across.transpose(0, 1), alpha.T, "xy"
    c = .25
    h = solver.dx
    dt = c*h
    moved = advect_plic(alpha, u, v, dt, h, h, order=order, conservative_bounds=True, split_compression=True,
                        half_face_velocities=not linear_face_flux, linear_face_flux=linear_face_flux, swept_depth_moments=swept_mass_centroids, flux_ledger=solver.plic_flux_ledger)
    density = 1.+(ratio-1.)*moved
    ru = .5*(density[:, :-1]+density[:, 1:])
    rv = .5*(density[:-1]+density[1:])
    # A linear profile from +1 to -1 has half the integrated absolute
    # speed of two constant half-face streams at those same speeds.
    exchange = .5*c if mixed_face and linear_face_flux else c
    expected = pulse + exchange*(rho_plus*(pulse.roll(1)-pulse)+rho_minus*(pulse.roll(-1)-pulse))/(rho_plus+rho_minus)
    if smooth:
        shift = k*dt
        if mixed_face and linear_face_flux:
            # Average translated Fourier modes over a uniform distribution
            # of speeds in [-1, 1] across the affine normal profile.
            expected = .5 + amplitude * phase.sin() * (math.sin(shift)/shift)
        else:
            expected = .5 + amplitude*(rho_plus*(phase-shift).sin() +
                                       rho_minus*(phase+shift).sin())/(rho_plus+rho_minus)
    result = {}
    for name, directional in (("net", False), ("directional", True)):
        solver.tp.directional_plic_momentum = directional
        solver.tp.reconstruct_counterflow = directional and reconstruct_counterflow
        solver.tp.swept_mass_centroids = directional and swept_mass_centroids
        du, dv = solver._plic_momentum_increment(u.mean(dim=-1), v.mean(dim=-1), dt, ru, rv)
        measured = pulse + (du[:, n//2] if axis == "y" else dv[n//2])
        # Interior dual cells have the analytic continuation of the sine on
        # both sides throughout the stencil. The compact pulse is zero at the ends.
        difference = measured - expected
        if smooth:
            difference = difference[2:-2]
        result[name] = dict(max_velocity_error_m_s=float(difference.abs().max()),
                            rms_velocity_error_m_s=float(difference.square().mean().sqrt()),
                            minimum_m_s=float(measured.min()), maximum_m_s=float(measured.max()))
        if not smooth:
            result[name]["relative_momentum_drift"] = float(measured.sum()/pulse.sum()-1.)
    return dict(cells=n, smooth=smooth, axis=axis, within_face=mixed_face, density_ratio=ratio, courant=c,
                flux_corrected=flux_corrected, linear_face_flux=linear_face_flux,
                reconstruct_counterflow=reconstruct_counterflow, swept_mass_centroids=swept_mass_centroids, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-face-flux", action="store_true")
    parser.add_argument("--flux-corrected", action="store_true")
    parser.add_argument("--smooth", action="store_true", help="measure the first step of a cell-averaged sine wave")
    parser.add_argument("--cells", type=int, nargs="+", default=[16])
    parser.add_argument("--reconstruct-counterflow", action="store_true")
    parser.add_argument("--swept-mass-centroids", action="store_true", help="integrate phase-weighted donor positions")
    args = parser.parse_args()
    if args.swept_mass_centroids and not (args.reconstruct_counterflow and args.linear_face_flux):
        parser.error("swept mass centroids require affine faces and counterflow reconstruction")
    if args.reconstruct_counterflow and not args.flux_corrected:
        parser.error("counterflow reconstruction requires --flux-corrected")
    if min(args.cells) < 8:
        parser.error("use at least eight cells")
    print(json.dumps([measure(ratio, axis, mixed, flux_corrected=args.flux_corrected,
                              linear_face_flux=args.linear_face_flux, smooth=args.smooth, n=n,
                              reconstruct_counterflow=args.reconstruct_counterflow, swept_mass_centroids=args.swept_mass_centroids) for n in args.cells for mixed in (False, True)
                      for axis in ("x", "y") for ratio in (1., 10., 1000.)], indent=2, allow_nan=False))
