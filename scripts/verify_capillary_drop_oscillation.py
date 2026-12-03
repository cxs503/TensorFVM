"""Measure mode-two oscillation of an elliptical 2D inviscid drop in a sealed square."""
import argparse
import json
import math

import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver
from tensorfvm.verification.bubble_rise import plic_phase_covariance
from tensorfvm.vof_verification.geometry import circle_alpha, ellipse_alpha


def quadrupole(alpha, x):
    mass = alpha.sum()
    cx = (alpha * x).sum() / mass
    cy = (alpha * x[:, None]).sum() / mass
    ixx = (alpha * (x - cx).square()).sum()
    iyy = (alpha * (x[:, None] - cy).square()).sum()
    return float((ixx - iyy) / (ixx + iyy))


def directional_quadrupole(alpha, dx, dy, angle):
    cov = plic_phase_covariance(alpha, dx, dy)
    trace = cov.trace()
    a, b = (cov[0,0]-cov[1,1])/trace, 2.*cov[0,1]/trace
    c, s = math.cos(2.*angle), math.sin(2.*angle)
    return float(c*a+s*b), float(-s*a+c*b)


def measure(cpd, box_diameters, deformation, curvature, *, angle_deg=None):
    radius, rho_in, rho_out, sigma = .125, 1., 1., 1.
    length = 2.*radius*box_diameters
    cells = cpd*box_diameters
    grid = GridConfig(nx=cells, ny=cells, length=length, height=length)
    config = TwoPhaseConfig(enabled=True, sealed_pressure_gauge=True, top_atmosphere=False,
                            hysing_walls=True, rho_liquid=rho_in, rho_gas=rho_out,
                            mu_liquid=0., mu_gas=0., sigma=sigma, gravity=0., surface_tension=True,
                            momentum_advection=True, momentum_advection_scheme="plic_mass",
                            vof_scheme="plic", csf_curvature=curvature)
    solver = TwoPhaseSolver(grid, config)
    # An area-preserving coordinate stretch maps the initial ellipse onto a disk.
    stretch = math.exp(deformation)
    if angle_deg is None:
        lx, ly = length/stretch, length*stretch
        alpha = circle_alpha(cells, cells, lx, ly, (.5*lx, .5*ly), radius)
    else:
        angle = math.radians(angle_deg)
        alpha = ellipse_alpha(cells, cells, length, length, (.5*length,.5*length),
                              (radius*stretch,radius/stretch), angle)
    solver.set_alpha(alpha)
    x = (torch.arange(cells, dtype=alpha.dtype) + .5)*solver.dx
    def observe(field):
        if angle_deg is None:
            return quadrupole(field, x), 0.
        return directional_quadrupole(field, solver.dx, solver.dy, angle)
    initial, initial_cross = observe(alpha)
    cross_samples = []
    mass = float(alpha.sum())
    omega = math.sqrt(6.*sigma/((rho_in+rho_out)*radius**3))
    period = 2.*math.pi/omega
    crossings, samples = [], []
    previous = initial
    steps = 0
    for k in range(1, 25):
        end = period*k/24.
        while solver.time < end:
            start = solver.time
            solver.step(min(end-start, solver.stable_time_step()))
            current, cross = observe(solver.alpha)
            if (previous > 0.) != (current > 0.):
                fraction = previous/(previous-current)
                crossings.append(start + fraction*(solver.time-start))
            previous = current
            steps += 1
        samples.append(previous/initial)
        if angle_deg is not None:
            cross_samples.append(cross/initial)
    measured = 2.*(crossings[1]-crossings[0]) if len(crossings) == 2 else None
    rotated = {} if angle_deg is None else dict(angle_deg=angle_deg, exact_initial_quadrupole=math.tanh(2*deformation),
            initial_cross_quadrupole=initial_cross, normalized_cross_quadrupole=cross_samples,
            rms_vs_linear=math.sqrt(sum((v-math.cos(2*math.pi*k/24.))**2 for k,v in enumerate(samples,1))/24))
    return dict(**rotated, curvature=curvature, cells_per_diameter=cpd, box_diameters=box_diameters,
                log_axis_stretch=deformation, radius_m=radius, sigma_N_m=sigma,
                density_inside_kg_m3=rho_in, density_outside_kg_m3=rho_out,
                analytic_period_s=period, first_cycle_crossings_s=crossings,
                measured_period_s=measured, period_relative_error=None if measured is None else measured/period-1.,
                initial_quadrupole=initial, sample_step_s=period/24., normalized_quadrupole=samples,
                relative_mass_drift=float(solver.alpha.sum())/mass-1., steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--box-diameters", type=int, default=4)
    parser.add_argument("--deformation", type=float, default=.04)
    parser.add_argument("--curvature", nargs="+", default=["divergence", "adaptive_height", "facet_normal"],
                        choices=("divergence", "adaptive_height", "facet_normal", "oriented_facet", "component_facet", "height_function", "height_facet", "height_parabola"))
    parser.add_argument("--angle-deg", type=float, nargs="+", help="rotate the initial ellipse and observe both PLIC quadrupole components")
    args = parser.parse_args()
    if min(args.cpd) < 4 or args.box_diameters < 2 or not 0. < args.deformation < .2:
        parser.error("use at least four cells per diameter, a box at least two diameters wide and 0 < deformation < 0.2")
    print(json.dumps([measure(n, args.box_diameters, args.deformation, c, angle_deg=angle)
                      for n in args.cpd for c in args.curvature for angle in (args.angle_deg or [None])], indent=2, allow_nan=False))
