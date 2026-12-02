"""Initial acceleration of stable and inverted two-layer cosine modes in a closed box."""
import argparse
from dataclasses import replace
import json
import math

import torch
from tensorfvm.two_phase_solver import GridConfig, TwoPhaseSolver

if __package__:
    from .verify_capillary_wave_geometry import cosine_fractions
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_capillary_wave_geometry import cosine_fractions
    from verify_hysing_units import make_hysing_solver


def potential_rate(k, rho_top, rho_bottom, gravity, sigma, depth_top, depth_bottom):
    """Signed linear coefficient eta''/eta (s^-2) with two impermeable lids."""
    inertia = rho_top/math.tanh(k*depth_top) + rho_bottom/math.tanh(k*depth_bottom)
    return ((rho_top-rho_bottom)*gravity*k - sigma*k**3)/inertia


def sample_y(field, height, dy, offset):
    fractional = height/dy-offset
    row = fractional.floor().long().clamp(0, field.shape[0]-2)
    col = torch.arange(field.shape[1], device=field.device)
    return torch.lerp(field[row,col], field[row+1,col], fractional-row)


class KnownGraphCurvature(TwoPhaseSolver):
    """Impulse control extending the initial signed graph curvature vertically onto faces."""

    def _csf_face_forces(self):
        def exact(x):
            angle = self.mode_k*x
            slope = -self.steepness*angle.sin()
            curvature = self.steepness*self.mode_k*angle.cos()/(1.+slope.square())**1.5
            return -curvature if self.inverted else curvature

        x = torch.arange(self.nx, dtype=self.alpha.dtype, device=self.alpha.device)*self.dx
        sigma = self.tp.sigma
        return (sigma*exact(x[1:])*self.alpha.diff(dim=1)/self.dx,
                sigma*exact(x+.5*self.dx)*self.alpha.diff(dim=0)/self.dy)


def mode_solver(n, mode, steepness, inverted, curvature, gravity, capillarity, inviscid=False):
    if mode < 1 or n < 2*mode or not 0. < steepness < .5:
        raise ValueError("use a resolved mode and small positive steepness")
    base = make_hysing_solver(2, 8, "plic", conservative_stress=True, harmonic_vertex=True,
                              mass_momentum=True, pressure_preconditioner="amg")
    config = replace(base.tp, csf_curvature=curvature, gravity=base.tp.gravity if gravity else 0.,
                     surface_tension=capillarity, sigma=base.tp.sigma if capillarity else 0.)
    if inviscid:
        config = replace(config, mu_liquid=0., mu_gas=0.)
    mesh = GridConfig(nx=n, ny=n, length=1., height=1.)
    k = mode*math.pi
    if curvature == "known":
        s = KnownGraphCurvature(mesh, config)
        s.inverted, s.mode_k, s.steepness = inverted, k, steepness
    else:
        s = TwoPhaseSolver(mesh, config)
    amplitude = steepness/k
    bottom = cosine_fractions(n, amplitude, k)
    phase = 1.-bottom if inverted else bottom
    s.set_alpha(phase)
    return s, bottom, phase


def impulse(n, mode, steepness=.04, *, inverted=True, curvature="divergence", gravity=True, capillarity=True, dt=.0001):
    if not math.isfinite(dt) or dt <= 0.:
        raise ValueError("time step must be finite and positive")
    s, bottom, phase = mode_solver(n, mode, steepness, inverted, curvature, gravity, capillarity)
    config = s.tp
    k = mode*math.pi
    amplitude = steepness/k
    s.step(dt)
    x = (torch.arange(n, dtype=phase.dtype)+.5)*s.dx
    basis = torch.cos(k*x)
    heights = .5+amplitude*basis
    v = sample_y(s.v, heights, s.dy, 0.)
    u = sample_y(.5*(s.u[:, :-1]+s.u[:, 1:]), heights, s.dy, .5)
    normal_rate = (v+u*steepness*torch.sin(k*x))/dt
    measured = float(2.*(basis*normal_rate).mean())/amplitude
    # A second phase sweep sees the projected impulse velocity. Its frozen
    # velocity scales as dt, so its height increment scales as dt squared.
    initial_phase_change = float((s.alpha-phase).abs().max())
    s._advect_vof(dt)
    ledger = s.plic_flux_ledger
    column_change = -ledger["gas_flux_x"].diff(dim=1).sum(dim=0)
    column_change += (ledger["gas_compression"]+ledger["gas_bounds_change"]).sum(dim=0)
    sign = 1. if inverted else -1.
    initial_mode = float(2.*(basis*(bottom.sum(dim=0)*s.dy-.5)).mean())
    flux_rate = sign*float(2.*(basis*column_change).mean())*s.dy/(dt**2*initial_mode)
    densities = (config.rho_liquid,config.rho_gas) if inverted else (config.rho_gas,config.rho_liquid)
    expected = potential_rate(k, *densities, config.gravity, config.sigma, .5, .5)
    flat_velocity = sample_y(s.v, torch.full_like(heights, .5), s.dy, 0.)
    return dict(cells=n, mode=mode, k_per_m=k, amplitude_m=amplitude, steepness=steepness,
                top_density_kg_m3=densities[0], bottom_density_kg_m3=densities[1], dt_s=dt,
                gravity_m_s2=config.gravity, sigma_n_m=config.sigma, curvature=curvature,
                transported_height_rate_s2=flux_rate, initial_height_mode_m=initial_mode,
                flat_face_rate_s2=float(2.*(basis*flat_velocity).mean())/(dt*amplitude),
                exact_rate_s2=expected, measured_rate_s2=measured, signed_error_s2=measured-expected,
                max_phase_change=initial_phase_change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[32,64,128])
    parser.add_argument("--modes", type=int, nargs="+", default=[2,6,8])
    parser.add_argument("--steepness", type=float, default=.04)
    args = parser.parse_args()
    rows = [impulse(n, m, args.steepness, inverted=inverted, curvature=method, gravity=g, capillarity=c)
            for n in args.cells for m in args.modes for inverted in (True, False)
            for method, g, c in (("divergence",True,False), ("divergence",False,True),
                                 ("divergence",True,True), ("adaptive_height",False,True),
                                 ("adaptive_height",True,True), ("height_fourth",False,True), ("height_fourth",True,True), ("known",False,True), ("known",True,True))]
    print(json.dumps(rows,indent=2,allow_nan=False))
