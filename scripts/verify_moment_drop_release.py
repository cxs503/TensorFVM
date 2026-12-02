"""Measure the projected initial shape acceleration of an inviscid mode-two drop."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import torch
from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig
from tensorfvm.vof_free_surface_verification import _mac_kinetic_energy
if __package__:
    from . import hysing_restart
    from .verify_capillary_drop_oscillation import quadrupole
    from .verify_hysing_material_transport import mac_velocity
    from .verify_hysing_moment_feedback import FeedbackSolver
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    import hysing_restart
    from verify_capillary_drop_oscillation import quadrupole
    from verify_hysing_material_transport import mac_velocity
    from verify_hysing_moment_feedback import FeedbackSolver
    from verify_hysing_reference_grid import polygon_cell_moments


def shape_acceleration(solver,a,b,dt,vertices):
    """Differentiate the normalized quadrupole by integrating the material boundary velocity."""
    angle=(np.arange(vertices)+.5)*(2.*np.pi/vertices)
    c,s=np.cos(angle),np.sin(angle)
    x,y=a*c,b*s
    centre=.5*solver.nx*solver.dx
    points=centre+np.stack((x,y),axis=1)
    velocity=mac_velocity(points,solver.u.numpy(),solver.v.numpy(),solver.dx,solver.dy)
    # n ds/dθ=(b cos θ,a sin θ). The drop was initially at rest,
    # so the one-step velocity divided by dt gives its projected acceleration.
    normal_flux=(velocity[:,0]*b*c+velocity[:,1]*a*s)/dt
    inertia=np.pi*a*b*(a*a+b*b)/4.
    q=(a*a-b*b)/(a*a+b*b)
    weight=(x*x-y*y)-q*(x*x+y*y)
    return float(2.*np.pi*(weight*normal_flux).mean()/inertia)


def normal_acceleration_spectrum(solver, a, b, dt, scale, vertices=4096):
    """Resolve the initial interface acceleration in the ellipse parameter angle."""
    angle = (np.arange(vertices)+.5)*(2.*np.pi/vertices)
    c, s = np.cos(angle), np.sin(angle)
    x = .5*solver.nx*solver.dx+a*c
    y = .5*solver.ny*solver.dy+b*s
    velocity = mac_velocity(np.column_stack((x,y)), solver.u.numpy(), solver.v.numpy(),
                            solver.dx, solver.dy)
    normal_speed = (velocity[:,0]*b*c+velocity[:,1]*a*s)/np.hypot(b*c,a*s)
    signal = normal_speed/(dt*scale)
    terms = []
    for mode in range(1, 13):
        terms.append(dict(mode=mode, cosine=float(2.*np.mean(signal*np.cos(mode*angle))),
                          sine=float(2.*np.mean(signal*np.sin(mode*angle)))))
    m2 = terms[1]
    residual = signal - m2["cosine"]*np.cos(2.*angle) - m2["sine"]*np.sin(2.*angle)
    return dict(scale_m_s2=scale, samples=vertices, mean=float(signal.mean()), modes=terms,
                nonquadrupole_rms=float(np.sqrt(np.mean(residual**2))))


class DropWorkSolver(FeedbackSolver):
    """Accepted-step impulse work for the inviscid equal-density closed drop."""

    def __init__(self, grid, config):
        super().__init__(grid, config)
        self.step_work = dict(capillary_J_m=0., momentum_transport_J_m=0.,
                              pressure_J_m=0., max_step_closure_error_J_m=0.)

    def _csf_face_forces(self):
        self.capillary_force = super()._csf_face_forces()
        return self.capillary_force

    def _plic_momentum_increment(self, u, v, dt, rho_u, rho_v):
        self.transport_increment = super()._plic_momentum_increment(u, v, dt, rho_u, rho_v)
        return self.transport_increment

    def step(self, dt):
        # The mass-transport step replaces velocity arrays before any writes.
        old_u, old_v = self.u, self.v
        result = super().step(dt)
        mid_u = .5 * (old_u[:, 1:-1] + self.u[:, 1:-1])
        mid_v = .5 * (old_v[1:-1] + self.v[1:-1])

        def work(x, y):
            return float((mid_u * x).sum() + (mid_v * y).sum()) * self.dx * self.dy

        capillary = dt * work(*self.capillary_force)
        transport = self.tp.rho_liquid * work(*self.transport_increment)
        pressure = -dt * work(self.p.diff(dim=1)/self.dx, self.p.diff(dim=0)/self.dy)
        change = float(_mac_kinetic_energy(self, self.u, self.v) -
                       _mac_kinetic_energy(self, old_u, old_v))
        self.step_work["capillary_J_m"] += capillary
        self.step_work["momentum_transport_J_m"] += transport
        self.step_work["pressure_J_m"] += pressure
        error = abs(change - capillary - transport - pressure)
        self.step_work["max_step_closure_error_J_m"] = max(
            self.step_work["max_step_closure_error_J_m"], error)
        return result


class AnalyticEllipseForce(FeedbackSolver):
    """Prescribe the exact initial ellipse curvature at the nearest interface point."""
    def _csf_face_forces(self):
        a,b=self.axes
        centre=.5*self.nx*self.dx
        output=[]
        for axis,h in ((1,self.dx),(0,self.dy)):
            if self.sharp:
                y0,x0=torch.meshgrid(torch.arange(self.ny,dtype=self.alpha.dtype),torch.arange(self.nx,dtype=self.alpha.dtype),indexing="ij")
                outside=(((x0+.5)*self.dx-centre).square()/a**2+((y0+.5)*self.dy-centre).square()/b**2>=1.)
                gradient=outside.to(self.alpha.dtype).diff(dim=axis)/h
            else:
                gradient=self.alpha.diff(dim=axis)/h
            j,i=torch.where(gradient!=0.)
            x=(i.to(gradient.dtype)+(1. if axis==1 else .5))*self.dx-centre
            y=(j.to(gradient.dtype)+(.5 if axis==1 else 1.))*self.dy-centre
            if self.sharp:
                if axis==1:
                    x=x.sign()*a*(1.-(y/b).square()).clamp_min(0.).sqrt()
                else:
                    y=y.sign()*b*(1.-(x/a).square()).clamp_min(0.).sqrt()
            angle=torch.atan2(y/b,x/a)
            if not self.sharp:
                for _ in range(8):
                    c,s=angle.cos(),angle.sin()
                    # The closest displacement is orthogonal to the ellipse tangent.
                    residual=(a*x)*s-(b*y)*c+(b*b-a*a)*s*c
                    derivative=(a*x)*c+(b*y)*s+(b*b-a*a)*(c*c-s*s)
                    angle-=torch.where(derivative.abs()>1e-15,residual/derivative,0.).clamp(-.35,.35)
            curvature=-a*b/((a*angle.sin()).square()+(b*angle.cos()).square()).pow(1.5)
            force=torch.zeros_like(gradient)
            force[j,i]=self.tp.sigma*curvature*gradient[j,i]
            output.append(force)
        return tuple(output)


def quadrupole_velocity(solver, radius):
    """Exact face averages of the unbounded circular mode at unit deformation rate."""
    x = (torch.arange(solver.nx+1, dtype=solver.alpha.dtype)-.5*solver.nx)*solver.dx
    y = (torch.arange(solver.ny+1, dtype=solver.alpha.dtype)-.5*solver.ny)*solver.dy
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r2 = xx.square()+yy.square()
    # The two potential flows have a continuous streamfunction on the circle.
    stream = xx*yy*(radius**2/r2.clamp_min(radius**2)).square()
    return stream.diff(dim=0)/solver.dy, -stream.diff(dim=1)/solver.dx


def square_mode_kinetic_norm(radius, length, inner_density, outer_density):
    """Integrate the unit-rate circular mode over the centred containing square."""
    if length < 2*radius:
        raise ValueError("the square must contain the reference circle")
    plane = math.pi*radius**4*(inner_density+outer_density)/4
    # Outside the circle |v|^2 = R^8/r^6. Integrating beyond the square
    # introduces the angular integral of max(|cos|,|sin|)^4 = 2+3*pi/4.
    exterior = outer_density*radius**8*(2/length)**4*(2.+3.*math.pi/4.)/8.
    return plane-exterior


def mode_energy(solver, basis, scale):
    """Project the velocity in the MAC kinetic-energy inner product."""
    u, v = basis
    energy = _mac_kinetic_energy(solver, solver.u, solver.v)
    norm = _mac_kinetic_energy(solver, u, v)
    # Polarization yields the cross term with the same face masses and wall weights.
    cross = (_mac_kinetic_energy(solver, solver.u+u, solver.v+v)
             - _mac_kinetic_energy(solver, solver.u-u, solver.v-v))*.25
    rate = cross/norm
    residual = _mac_kinetic_energy(solver, solver.u-rate*u, solver.v-rate*v)
    return dict(time_s=solver.time, deformation_rate_per_s=float(rate),
                kinetic_over_initial_excess=float(energy/scale),
                mode_over_initial_excess=float(rate.square()*norm/scale),
                residual_over_initial_excess=float(residual/scale))


def terminal_drop_energy(solver, initial_perimeter_m):
    """Lower bound on energy creation in a closed, quiescent release, per metre depth."""
    gas = 1. - solver.alpha
    area = float(gas.sum()) * solver.dx * solver.dy
    boundary = torch.cat((gas[0], gas[-1], gas[:, 0], gas[:, -1]))
    wall_fraction = float(boundary.max())
    kinetic = float(_mac_kinetic_energy(solver, solver.u, solver.v))
    # Clip on four lines in the outermost cell strips. By averaging across
    # each strip there is a line whose intersection with gas has length at
    # most strip gas area / strip width. Closing the clipped region costs at
    # most the sum of these lengths. All non-boundary cells stay inside.
    inner_area = float(gas[1:-1, 1:-1].sum()) * solver.dx * solver.dy
    cut_length = float((gas[0].sum() + gas[-1].sum()) * solver.dx
                       + (gas[:, 0].sum() + gas[:, -1].sum()) * solver.dy)
    perimeter_floor = max(0., 2 * math.sqrt(math.pi * inner_area) - cut_length)
    initial = solver.tp.sigma * initial_perimeter_m
    minimum = solver.tp.sigma * perimeter_floor
    return dict(gas_area_m2=area, max_wall_cell_gas_fraction=wall_fraction,
                inner_cell_gas_area_m2=inner_area, cut_length_upper_bound_m=cut_length,
                initial_surface_energy_J_m=initial, kinetic_energy_J_m=kinetic,
                minimum_surface_energy_J_m=minimum,
                energy_creation_lower_bound_J_m=kinetic + minimum - initial)


def oscillation(solver,omega,energy_reference=None,checkpoint=None, *, initial_perimeter_m=None, static=False):
    period=2.*math.pi/omega
    centres=(torch.arange(solver.nx,dtype=solver.alpha.dtype)+.5)*solver.dx
    initial=previous=quadrupole(1.-solver.alpha,centres)
    crossings=[]
    samples=[]
    energy_samples=[]
    if energy_reference is not None:
        radius, scale = energy_reference
        basis = quadrupole_velocity(solver, radius)
    gas0=float((1.-solver.alpha).sum())
    steps=0
    if checkpoint is not None:
        saved = hysing_restart.read_checkpoint(checkpoint)
        if saved is not None:
            hysing_restart.restore(solver,saved["solver"])
            if isinstance(solver, DropWorkSolver):
                solver.step_work = saved["step_work"]
            previous, steps = saved["previous"], saved["steps"]
            crossings, samples, energy_samples = saved["crossings"], saved["samples"], saved["energy"]
    for i in range(len(samples)+1,25):
        end=period*i/24.
        while solver.time<end:
            start=solver.time
            solver.step(min(end-start,solver.stable_time_step()))
            current=quadrupole(1.-solver.alpha,centres)
            if not static and (current>0.)!=(previous>0.):
                crossings.append(start+(solver.time-start)*previous/(previous-current))
            previous=current
            steps+=1
        samples.append(previous if static else previous/initial)
        if energy_reference is not None:
            energy_samples.append(mode_energy(solver, basis, scale))
        if checkpoint is not None:
            hysing_restart.write_checkpoint(checkpoint, dict(solver=hysing_restart.pack(solver),
                previous=previous, steps=steps, crossings=crossings, samples=samples, energy=energy_samples,
                step_work=getattr(solver, "step_work", None)))
    result = dict(steps=steps, quadrupole_samples=samples,
                  relative_gas_area_drift=float((1.-solver.alpha).sum())/gas0-1.)
    if static:
        result.update(observation_s=period, initial_quadrupole=initial,
                      peak_absolute_quadrupole=max(map(abs, samples)))
    else:
        exact = np.cos(2.*np.pi*np.arange(1,25)/24.)
        measured = 2.*(crossings[1]-crossings[0]) if len(crossings)==2 else None
        result.update(analytic_period_s=period, crossings_s=crossings, period_s=measured,
                      period_relative_error=None if measured is None else measured/period-1.,
                      quadrupole_rms=float(np.sqrt(np.mean((samples-exact)**2))))
    if energy_reference is not None:
        result.update(initial_linear_surface_excess_J_m=scale,energy_samples=energy_samples,
                      analytic_square_unit_rate_kinetic_J_m=square_mode_kinetic_norm(
                          radius, solver.nx*solver.dx, solver.tp.rho_gas, solver.tp.rho_liquid),
                      discrete_unit_rate_kinetic_J_m=float(_mac_kinetic_energy(solver,*basis)))
    if isinstance(solver, DropWorkSolver):
        result["impulse_work"] = dict(solver.step_work)
    if initial_perimeter_m is not None:
        result["terminal_energy_budget"] = terminal_drop_energy(solver, initial_perimeter_m)
    return result


def run(cpd,box,epsilon,*,full_cycle=False,models=None,measure_energy=False,release_spectrum=False,checkpoint_dir=None,step_work=False):
    if epsilon == 0. and not full_cycle:
        raise ValueError("the circular rest control requires a full observation period")
    radius=.125
    a,b=radius*math.exp(epsilon),radius*math.exp(-epsilon)
    n=cpd*box
    length=2.*radius*box
    h=length/n
    angle=np.arange(4096)*(2.*np.pi/4096)
    points=np.column_stack((length*.5+a*np.cos(angle),length*.5+b*np.sin(angle)))
    gas,m=polygon_cell_moments([points.tolist()],n,n,h,h)
    cfg=TwoPhaseConfig(enabled=True,sealed_pressure_gauge=True,top_atmosphere=False,hysing_walls=True,
                       rho_liquid=1.,rho_gas=1.,mu_liquid=0.,mu_gas=0.,gravity=0.,sigma=1.,surface_tension=True,
                       momentum_advection=True,momentum_advection_scheme="plic_mass",vof_scheme="plic",
                       csf_curvature="component_facet",pressure_preconditioner="amg")
    grid=GridConfig(nx=n,ny=n,length=length,height=length)
    reference_omega2=6.*cfg.sigma/((cfg.rho_liquid+cfg.rho_gas)*radius**3)
    reference_accel=-reference_omega2*(a*a-b*b)/(a*a+b*b)
    samples={}
    if models is None:
        models=["elvira","aligned","compact","stress","matched","sharp","height_facet"]
        if not full_cycle:
            models=["analytic","sharp_analytic"]+models
    for name in models:
        curvature = "component_facet"
        if name in ("height_facet","plic_height","moment_donor_tangent"):
            curvature = "height_facet"
        elif name in ("moment_variational","moment_reconstructed_variational","moment_lvira_variational","moment_quadratic_variational","plic_variational"):
            curvature = "height_variational"
        elif name in ("moment_parabola","plic_parabola"):
            curvature = "height_parabola"
        elif name in ("moment_bracketed","plic_bracketed"):
            curvature = "height_bracketed"
        config=replace(cfg,csf_facet_radius=1 if name=="compact" else 2,
                       csf_balance={"stress":"facet_stress","sharp":"sharp_facet"}.get(name,"balanced"),
                       csf_curvature=curvature)
        solver_type = DropWorkSolver if step_work else FeedbackSolver
        if name in ("analytic", "sharp_analytic"):
            solver_type = AnalyticEllipseForce
        solver = solver_type(grid, config)
        donor_fits = {"moment_reconstructed_variational": "youngs",
                      "moment_lvira_variational": "lvira",
                      "moment_quadratic_variational": "height_quadratic"}
        solver.reconstruct_transport_moments = name in donor_fits
        solver.donor_normal_method = donor_fits.get(name, "youngs")
        solver.transport_donor_moment = name=="moment_donor_tangent"
        solver.axes=(a,b)
        solver.sharp=name=="sharp_analytic"
        solver.set_alpha(1.-gas)
        solver.mode="plic_donor" if name in ("plic_height","plic_component","plic_variational","plic_parabola","plic_bracketed") else "moments"
        solver.moments=m.clone()
        solver.moment_curvature=name not in ("elvira","height_facet","moment_donor_tangent","plic_height","plic_component","moment_variational","moment_reconstructed_variational","moment_lvira_variational","moment_quadratic_variational","plic_variational","moment_parabola","plic_parabola","moment_bracketed","plic_bracketed")
        solver.align_moment_normals=solver.moment_curvature
        solver.match_work=name=="matched"
        solver.p=cfg.sigma/radius*(gas-gas.mean())
        if full_cycle:
            if name in ("analytic","sharp_analytic"):
                raise ValueError("the prescribed initial ellipse only applies at release")
            excess = 1.5*math.pi*radius*cfg.sigma*epsilon**2
            reference = (radius, excess) if measure_energy and epsilon > 0 else None
            perimeter = (float(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum())
                         if measure_energy or epsilon == 0 else None)
            if checkpoint_dir is None:
                samples[name]=oscillation(solver,math.sqrt(reference_omega2),reference,
                                          initial_perimeter_m=perimeter, static=epsilon == 0.)
            else:
                path=hysing_restart.checkpoint_path(checkpoint_dir,"drop",dict(version=2 if step_work else 1,cpd=cpd,box=box,
                    stretch=epsilon,model=name,energy=measure_energy))
                with hysing_restart.checkpoint_lock(path):
                    samples[name]=oscillation(solver,math.sqrt(reference_omega2),reference,path,
                                              initial_perimeter_m=perimeter, static=epsilon == 0.)
            continue
        dt=solver.stable_time_step()
        solver.step(dt)
        lo,hi=[shape_acceleration(solver,a,b,dt,k) for k in (4096,8192)]
        samples[name]=dict(acceleration_per_s2=hi,relative_signed_error=(hi-reference_accel)/abs(reference_accel),
                           quadrature_change_per_s2=abs(hi-lo),dt_s=dt)
        if release_spectrum:
            samples[name]["normal_spectrum"] = normal_acceleration_spectrum(
                solver,a,b,dt,radius*epsilon*reference_omega2)
    return dict(cpd=cpd,full_cycle=full_cycle,box_diameters=box,log_axis_stretch=epsilon,radius_m=radius,
                reference_omega_per_s=math.sqrt(reference_omega2),reference_acceleration_per_s2=reference_accel,methods=samples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd",type=int,nargs="+",default=[8,16,32])
    p.add_argument("--box",type=int,nargs="+",default=[4,6])
    p.add_argument("--deformation",type=float,nargs="+",default=[.02,.04])
    p.add_argument("--full-cycle",action="store_true",help="track the material quadrupole over a theoretical period")
    p.add_argument("--checkpoint-dir",type=Path,help="resume a full cycle at a completed observation time")
    p.add_argument("--release-spectrum",action="store_true",help="resolve angular harmonics of the initial normal acceleration")
    p.add_argument("--step-work",action="store_true",help="sum actual capillary, transport and pressure impulse work")
    p.add_argument("--mode-energy",action="store_true",help="project the full-cycle velocities on the analytic circular mode")
    p.add_argument("--models",nargs="+",choices=("analytic","sharp_analytic","elvira","aligned","compact","stress","matched","sharp","height_facet","plic_height","plic_component","moment_variational","moment_reconstructed_variational","moment_lvira_variational","moment_quadratic_variational","plic_variational","moment_parabola","plic_parabola","moment_bracketed","plic_bracketed","moment_donor_tangent"))
    args=p.parse_args()
    if 0. in args.deformation and not args.full_cycle:
        p.error("zero deformation requires --full-cycle")
    if args.release_spectrum and args.full_cycle:
        p.error("--release-spectrum requires the initial release")
    if args.step_work and not args.full_cycle:
        p.error("--step-work requires --full-cycle")
    if args.mode_energy and not args.full_cycle:
        p.error("--mode-energy requires --full-cycle")
    if min(args.cpd)<4 or min(args.box)<2 or not all(0.<=e<.2 for e in args.deformation):
        p.error("use at least four cells per diameter, box widths of two diameters or more, and 0 <= deformation < .2")
    print(json.dumps([run(n,box,e,full_cycle=args.full_cycle,models=args.models,measure_energy=args.mode_energy,release_spectrum=args.release_spectrum,checkpoint_dir=args.checkpoint_dir,step_work=args.step_work) for n in args.cpd for box in args.box for e in args.deformation],indent=2,allow_nan=False))
