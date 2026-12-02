"""Measure the projected initial shape acceleration of an inviscid mode-two drop."""
import argparse
from dataclasses import replace
import json
import math

import numpy as np
import torch
from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig
if __package__:
    from .verify_capillary_drop_oscillation import quadrupole
    from .verify_hysing_material_transport import mac_velocity
    from .verify_hysing_moment_feedback import FeedbackSolver
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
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


def oscillation(solver,omega):
    period=2.*math.pi/omega
    centres=(torch.arange(solver.nx,dtype=solver.alpha.dtype)+.5)*solver.dx
    initial=previous=quadrupole(1.-solver.alpha,centres)
    crossings=[]
    samples=[]
    gas0=float((1.-solver.alpha).sum())
    steps=0
    for i in range(1,25):
        end=period*i/24.
        while solver.time<end:
            start=solver.time
            solver.step(min(end-start,solver.stable_time_step()))
            current=quadrupole(1.-solver.alpha,centres)
            if (current>0.)!=(previous>0.):
                crossings.append(start+(solver.time-start)*previous/(previous-current))
            previous=current
            steps+=1
        samples.append(previous/initial)
    exact=np.cos(2.*np.pi*np.arange(1,25)/24.)
    measured=2.*(crossings[1]-crossings[0]) if len(crossings)==2 else None
    return dict(steps=steps,analytic_period_s=period,crossings_s=crossings,period_s=measured,
                period_relative_error=None if measured is None else measured/period-1.,
                quadrupole_rms=float(np.sqrt(np.mean((samples-exact)**2))),quadrupole_samples=samples,
                relative_gas_area_drift=float((1.-solver.alpha).sum())/gas0-1.)


def run(cpd,box,epsilon,*,full_cycle=False,models=None):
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
        config=replace(cfg,csf_facet_radius=1 if name=="compact" else 2,
                       csf_balance={"stress":"facet_stress","sharp":"sharp_facet"}.get(name,"balanced"),
                       csf_curvature="height_facet" if name=="height_facet" else "component_facet")
        solver=(AnalyticEllipseForce if name in ("analytic","sharp_analytic") else FeedbackSolver)(grid,config)
        solver.axes=(a,b)
        solver.sharp=name=="sharp_analytic"
        solver.set_alpha(1.-gas)
        solver.mode="moments"
        solver.moments=m.clone()
        solver.moment_curvature=name not in ("elvira","height_facet")
        solver.align_moment_normals=solver.moment_curvature
        solver.match_work=name=="matched"
        solver.p=cfg.sigma/radius*(gas-gas.mean())
        if full_cycle:
            if name in ("analytic","sharp_analytic"):
                raise ValueError("the prescribed initial ellipse only applies at release")
            samples[name]=oscillation(solver,math.sqrt(reference_omega2))
            continue
        dt=solver.stable_time_step()
        solver.step(dt)
        lo,hi=[shape_acceleration(solver,a,b,dt,k) for k in (4096,8192)]
        samples[name]=dict(acceleration_per_s2=hi,relative_signed_error=(hi-reference_accel)/abs(reference_accel),
                           quadrature_change_per_s2=abs(hi-lo),dt_s=dt)
    return dict(cpd=cpd,full_cycle=full_cycle,box_diameters=box,log_axis_stretch=epsilon,radius_m=radius,
                reference_omega_per_s=math.sqrt(reference_omega2),reference_acceleration_per_s2=reference_accel,methods=samples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd",type=int,nargs="+",default=[8,16,32])
    p.add_argument("--box",type=int,nargs="+",default=[4,6])
    p.add_argument("--deformation",type=float,nargs="+",default=[.02,.04])
    p.add_argument("--full-cycle",action="store_true",help="track the material quadrupole over a theoretical period")
    p.add_argument("--models",nargs="+",choices=("analytic","sharp_analytic","elvira","aligned","compact","stress","matched","sharp","height_facet"))
    args=p.parse_args()
    if min(args.cpd)<4 or min(args.box)<2 or not all(0.<e<.2 for e in args.deformation):
        p.error("use at least four cells per diameter, box widths of two diameters or more, and 0 < deformation < .2")
    print(json.dumps([run(n,box,e,full_cycle=args.full_cycle,models=args.models) for n in args.cpd for box in args.box for e in args.deformation],indent=2,allow_nan=False))
