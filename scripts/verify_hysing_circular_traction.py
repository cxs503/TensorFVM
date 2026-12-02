"""Viscous normal and shear stress across a circular two-material Couette interface."""
import argparse
from dataclasses import replace
import json

import torch

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.vof_verification.geometry import circle_alpha
if __package__:
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_units import make_hysing_solver


def annulus(n, model, ratio=100., offset=.25, rotation=0.):
    if n < 24:
        raise ValueError("use at least 24 cells per diameter to isolate the annular stencils")
    if model not in ("harmonic", "geometric_youngs", "geometric_elvira"):
        raise ValueError("unknown stress model")
    geometric = model != "harmonic"
    parent = make_hysing_solver(2, n, "plic", conservative_stress=True, harmonic_vertex=True,
                                plic_normal=geometric, plic_vertex=geometric, planar_shear=geometric,
                                stress_reconstruction=model.removeprefix("geometric_") if geometric else None)
    config = replace(parent.tp, mu_gas=parent.tp.mu_liquid/ratio)
    solver = TwoPhaseSolver(parent.config, config)
    h, radius = solver.dx, .25
    cx, cy = .5+offset*h, .5-.5*offset*h
    gas = circle_alpha(solver.nx,solver.ny,1.,2.,(cx,cy),radius)
    solver.set_alpha(1.-gas)
    x = h*torch.arange(solver.nx+1, dtype=gas.dtype) - cx
    y = h*torch.arange(solver.ny+1, dtype=gas.dtype) - cy
    xc, yc = .5*(x[1:]+x[:-1]), .5*(y[1:]+y[:-1])

    def angular_speed(a,b):
        r2 = (a*a+b*b).clamp_min((radius/2.)**2)
        mu = torch.where(r2 < radius**2, torch.full_like(r2, config.mu_gas), config.mu_liquid)
        return (1.-radius**2/r2)/(2.*mu) + rotation

    u = -yc[:, None]*angular_speed(x, yc[:, None])
    v = xc*angular_speed(xc, y[:, None])
    xx, yy, xy = solver._hysing_stresses(u, v)
    fu, fv = solver._hysing_stress_forces(u, v)
    r2c = xc.square()+yc[:, None].square()
    r2v = x.square()+y[:, None].square()
    target_xx = -2.*radius**2 * xc*yc[:, None]/r2c.clamp_min((radius/2.)**2).square()
    target_xy = radius**2 * (x.square()-y[:, None].square())/r2v.clamp_min((radius/2.)**2).square()

    def errors(field, r2):
        values = field[(r2.sqrt()-radius).abs() <= 1.5*h]
        return dict(samples=values.numel(), rms=float(values.square().mean().sqrt()),
                    maximum=float(values.abs().max()))

    return dict(cells_per_diameter=n, viscosity_ratio=ratio, model=model, offset_cells=offset,
                normal_x_error_pa=errors(xx-target_xx, r2c), normal_y_error_pa=errors(yy+target_xx, r2c),
                shear_error_pa=errors(xy-target_xy, r2v),
                h_force_x_error_pa=errors(h*fu,x[1:-1].square()+yc[:, None].square()),
                h_force_y_error_pa=errors(h*fv,xc.square()+y[1:-1, None].square()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, default=[32, 64, 128])
    args = parser.parse_args()
    rows = [annulus(n, model, ratio, offset) for n in args.cpd for ratio in (1., 100.)
            for offset in (0., .25) for model in ("harmonic","geometric_youngs","geometric_elvira")]
    print(json.dumps(rows,indent=2,allow_nan=False))
