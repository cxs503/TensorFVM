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


class KnownGraphForces(TwoPhaseSolver):
    """Impulse controls evaluating curvature and gravitational potential on the known interface."""

    def _csf_face_forces(self):
        def exact(x):
            angle = self.mode_k*x
            slope = -self.steepness*angle.sin()
            curvature = self.steepness*self.mode_k*angle.cos()/(1.+slope.square())**1.5
            return -curvature if self.inverted else curvature

        x = torch.arange(self.nx, dtype=self.alpha.dtype, device=self.alpha.device)*self.dx
        if self.tp.csf_curvature == "known":
            sigma = self.tp.sigma
            fx = sigma*exact(x[1:])*self.alpha.diff(dim=1)/self.dx
            fy = sigma*exact(x+.5*self.dx)*self.alpha.diff(dim=0)/self.dy
        else:
            fx, fy = super()._csf_face_forces()
        if self.gravity_at_graph:
            # Apply g*Y_interface*grad(rho) with the pressure transformed by
            # adding rho*g*y. After subtracting the original gravity source,
            # the extra face force is g*(Y_interface-y_face)*grad(rho).
            y = torch.arange(self.ny, dtype=x.dtype, device=x.device)[:, None]*self.dy
            amplitude = self.steepness/self.mode_k
            surface_x = .5+amplitude*(self.mode_k*x[1:]).cos()
            surface_y = .5+amplitude*(self.mode_k*(x+.5*self.dx)).cos()
            buoyancy = self.tp.gravity*(self.tp.rho_liquid-self.tp.rho_gas)
            bx = buoyancy*(surface_x-(y+.5*self.dy))*self.alpha.diff(dim=1)/self.dx
            by = buoyancy*(surface_y-y[1:])*self.alpha.diff(dim=0)/self.dy
            fx, fy = (bx, by) if fx is None else (fx+bx, fy+by)
        return fx, fy


def mode_solver(n, mode, steepness, inverted, curvature, gravity, capillarity, inviscid=False, right_angle_sidewalls=False, matched_density_ratio=None, gravity_at_graph=False, plic_gravity=False, stress_reconstruction=None, *, solver_factory=TwoPhaseSolver):
    if gravity_at_graph and plic_gravity:
        raise ValueError("choose either known or reconstructed interface potential")
    if mode < 1 or n < 2*mode or not 0. < steepness < .5:
        raise ValueError("use a resolved mode and small positive steepness")
    base = make_hysing_solver(2, 8, "plic", conservative_stress=True, harmonic_vertex=True,
                              mass_momentum=True, pressure_preconditioner="amg")
    config = replace(base.tp, csf_curvature=curvature, csf_right_angle_sidewalls=right_angle_sidewalls, plic_gravity_potential=plic_gravity, gravity=base.tp.gravity if gravity else 0.,
                     surface_tension=capillarity, sigma=base.tp.sigma if capillarity else 0.)
    if matched_density_ratio is not None:
        if not math.isfinite(matched_density_ratio) or matched_density_ratio <= 1.:
            raise ValueError("a matched density ratio must be finite and greater than one")
        # Equal layer depths make the linear inertia proportional to the sum
        # of densities. Hold both this sum and the buoyancy jump fixed.
        total = config.rho_liquid+config.rho_gas
        light = total/(1.+matched_density_ratio)
        heavy = total-light
        g = config.gravity*(config.rho_liquid-config.rho_gas)/(heavy-light)
        config = replace(config, rho_liquid=heavy, rho_gas=light, gravity=g)
    if stress_reconstruction is not None:
        config = replace(config, stress_reconstruction=stress_reconstruction, plic_normal_viscosity=True,
                         plic_vertex_fraction=True, planar_shear_viscosity=True)
    if inviscid:
        config = replace(config, mu_liquid=0., mu_gas=0.)
    mesh = GridConfig(nx=n, ny=n, length=1., height=1.)
    k = mode*math.pi
    if curvature == "known" or gravity_at_graph:
        s = KnownGraphForces(mesh, config)
        s.gravity_at_graph = gravity_at_graph
        s.inverted, s.mode_k, s.steepness = inverted, k, steepness
    else:
        s = solver_factory(mesh, config)
    amplitude = steepness/k
    bottom = cosine_fractions(n, amplitude, k)
    phase = 1.-bottom if inverted else bottom
    s.set_alpha(phase)
    return s, bottom, phase


def impulse(n, mode, steepness=.04, *, inverted=True, curvature="divergence", gravity=True, capillarity=True, dt=.0001, right_angle_sidewalls=False, matched_density_ratio=None, gravity_at_graph=False, plic_gravity=False):
    if not math.isfinite(dt) or dt <= 0.:
        raise ValueError("time step must be finite and positive")
    s, bottom, phase = mode_solver(n, mode, steepness, inverted, curvature, gravity, capillarity,
                                  right_angle_sidewalls=right_angle_sidewalls, matched_density_ratio=matched_density_ratio,
                                  gravity_at_graph=gravity_at_graph, plic_gravity=plic_gravity)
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
                plic_gravity=plic_gravity, gravity_at_graph=gravity_at_graph, right_angle_sidewalls=right_angle_sidewalls, top_density_kg_m3=densities[0], bottom_density_kg_m3=densities[1], dt_s=dt,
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
    parser.add_argument("--right-angle-sidewalls", action="store_true")
    parser.add_argument("--matched-density-ratio", type=float, help="vary density contrast at fixed linear inertia and buoyancy jump")
    parser.add_argument("--known-gravity-potential", action="store_true", help="evaluate the buoyancy jump on the analytic graph")
    parser.add_argument("--plic-gravity-potential", nargs="?", const=True, default=False, choices=("length_weighted",),
                        help="use facet gravity, optionally integrating facet elevation by physical length")
    args = parser.parse_args()
    rows = [impulse(n, m, args.steepness, inverted=inverted, curvature=method, gravity=g, capillarity=c,
                    right_angle_sidewalls=args.right_angle_sidewalls, matched_density_ratio=args.matched_density_ratio,
                    gravity_at_graph=args.known_gravity_potential, plic_gravity=args.plic_gravity_potential)
            for n in args.cells for m in args.modes for inverted in (True, False)
            for method, g, c in (("divergence",True,False), ("divergence",False,True),
                                 ("divergence",True,True), ("adaptive_height",False,True),
                                 ("adaptive_height",True,True), ("height_fourth",False,True), ("height_fourth",True,True), ("known",False,True), ("known",True,True))]
    print(json.dumps(rows,indent=2,allow_nan=False))
