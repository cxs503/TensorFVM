"""Compare finite-volume facet curvature with the analytic curvature of an off-grid circle."""
import argparse
import json
import numpy as np
from tensorfvm.two_phase_curvature import facet_normal_curvature
if __package__:
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from verify_hysing_reference_grid import polygon_cell_moments


def circle_fields(n,vertices,aspect):
    dx,dy=1./n,aspect/n
    radius=.213
    angle=np.arange(vertices)*(2.*np.pi/vertices)
    loop=np.column_stack((.487+radius*np.cos(angle),.493+radius*np.sin(angle)))
    gas,m=polygon_cell_moments([loop.tolist()],n,round(1./dy),dx,dy)
    return dx,dy,radius,gas,m


def run(n,vertices,aspect):
    dx,dy,radius,gas,m=circle_fields(n,vertices,aspect)
    alpha=1.-gas
    weight=gas*(1.-gas)
    result={}
    for name,moments in (("elvira",None),("moments",-m)):
        curvature=facet_normal_curvature(alpha,dx,dy,preserve_enclosed=True,phase_moments=moments)
        err=(curvature*radius+1.).abs()
        result[name]=dict(weighted_relative_mae=float((weight*err).sum()/weight.sum()),
                          max_relative_error=float(err[weight>1e-4].max()))
    return dict(nx=n,dx=dx,dy=dy,radius_m=radius,vertices=vertices,
                relative_polygon_area_error=abs(float(gas.sum())*dx*dy/(np.pi*radius**2)-1.),methods=result)


def pressure_step(n,vertices):
    from dataclasses import replace
    from tensorfvm.two_phase_solver import GridConfig
    from tensorfvm.twophase_gap import make_hysing_solver
    if __package__:
        from .verify_hysing_fragment_equilibrium import KnownCurvature
        from .verify_hysing_moment_feedback import FeedbackSolver
    else:
        from verify_hysing_fragment_equilibrium import KnownCurvature
        from verify_hysing_moment_feedback import FeedbackSolver

    dx,dy,radius,gas,gas_m=circle_fields(n,vertices,1.)
    template=make_hysing_solver(2,8,"plic",mass_momentum=True,conservative_stress=True,
                                harmonic_vertex=True,implicit_viscous_stress=True,pressure_preconditioner="amg")
    output={}
    for name in ("known","elvira","moments"):
        cls=KnownCurvature if name=="known" else FeedbackSolver
        config=replace(template.tp,gravity=0.,csf_curvature="component_facet")
        solver=cls(GridConfig(nx=n,ny=n,length=1.,height=1.),config)
        solver.radius=radius
        solver.set_alpha(1.-gas)
        if name!="known":
            solver.mode="moments"
            solver.moments=gas_m.clone()
            solver.moment_curvature=name=="moments"
        jump=config.sigma/radius
        centred=gas-gas.mean()
        solver.p=jump*centred
        dt=solver.stable_time_step()
        solver.step(dt)
        fitted=float(((solver.p-solver.p.mean())*centred).sum()/centred.square().sum())
        output[name]=dict(dt_s=dt,pressure_jump_pa=fitted,relative_jump_error=abs(fitted/jump-1.),
                          spurious_speed_m_s=max(float(solver.u.abs().max()),float(solver.v.abs().max())))
    return dict(nx=n,radius_m=radius,vertices=vertices,analytic_jump_pa=jump,methods=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",nargs="+",type=int,default=[32,64,128])
    p.add_argument("--vertices",nargs="+",type=int,default=[2048,4096])
    p.add_argument("--aspect",nargs="+",type=float,default=[1.,1.5])
    p.add_argument("--pressure-step",action="store_true",help="advance one static Young-Laplace step on square grids")
    args=p.parse_args()
    if min(args.cells)<8 or min(args.vertices)<8 or not all(0.<v<=2. for v in args.aspect):
        p.error("use at least eight cells and vertices and aspect ratios in (0,2]")
    results=([pressure_step(n,v) for n in args.cells for v in args.vertices] if args.pressure_step else
             [run(n,v,a) for n in args.cells for v in args.vertices for a in args.aspect])
    print(json.dumps(results,indent=2,allow_nan=False))
