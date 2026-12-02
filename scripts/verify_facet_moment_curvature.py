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


def pressure_step(n,vertices,steps=1,*,end_time=None,surface_stress=False,match_work=False,sharp_jump=False):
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
    solvers={}
    methods=["known","elvira","moments","aligned"]
    if surface_stress:
        methods.append("surface_stress")
    if match_work:
        methods.append("matched_work")
    if sharp_jump:
        methods.extend(("sharp_known","sharp"))
    def sharp_gas(alpha):
        return .5*((alpha<.5).to(alpha.dtype)+(alpha<=.5).to(alpha.dtype))
    class KnownSharpJump(KnownCurvature):
        def _csf_face_forces(self):
            pressure=self.tp.sigma/self.radius*sharp_gas(self.alpha)
            return pressure.diff(dim=1)/self.dx,pressure.diff(dim=0)/self.dy
    for name in methods:
        cls={"known":KnownCurvature,"sharp_known":KnownSharpJump}.get(name,FeedbackSolver)
        config=replace(template.tp,gravity=0.,csf_curvature="component_facet")
        if name=="sharp":
            config.csf_balance="sharp_facet"
        if name=="surface_stress":
            config.csf_balance="facet_stress"
        solver=cls(GridConfig(nx=n,ny=n,length=1.,height=1.),config)
        solver.radius=radius
        solver.set_alpha(1.-gas)
        if name not in ("known","sharp_known"):
            solver.mode="moments"
            solver.moments=gas_m.clone()
            solver.moment_curvature=name!="elvira"
            solver.align_moment_normals=name in ("aligned","surface_stress","matched_work","sharp")
            solver.match_work=name=="matched_work"
        jump=config.sigma/radius
        colour=sharp_gas(solver.alpha) if name in ("sharp","sharp_known") else gas
        centred=colour-colour.mean()
        solver.p=jump*centred
        solvers[name]=solver
    peak=dict.fromkeys(solvers,0.)
    count=0
    while (count<steps if end_time is None else solvers["known"].time<end_time):
        dt=min(solver.stable_time_step() for solver in solvers.values())
        if end_time is not None:
            dt=min(dt,end_time-solvers["known"].time)
        count+=1
        for name,solver in solvers.items():
            solver.step(dt)
            peak[name]=max(peak[name],float(solver.u.abs().max()),float(solver.v.abs().max()))
    for name,solver in solvers.items():
        final=1.-solver.alpha
        colour=sharp_gas(solver.alpha) if name in ("sharp","sharp_known") else final
        centred=colour-colour.mean()
        fitted=float(((solver.p-solver.p.mean())*centred).sum()/centred.square().sum())
        bulk=float(solver.p[final>.99].mean()-solver.p[final<.01].mean())
        output[name]=dict(bulk_jump_pa=bulk,bulk_jump_relative_error=abs(bulk/jump-1.),dt_s=dt,pressure_jump_pa=fitted,relative_jump_error=abs(fitted/jump-1.),
                          spurious_speed_m_s=peak[name],shape_l1_m2=float((final-gas).abs().sum())*dx*dy)
    return dict(nx=n,radius_m=radius,vertices=vertices,steps=count,end_s=solver.time,analytic_jump_pa=jump,methods=output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",nargs="+",type=int,default=[32,64,128])
    p.add_argument("--vertices",nargs="+",type=int,default=[2048,4096])
    p.add_argument("--aspect",nargs="+",type=float,default=[1.,1.5])
    p.add_argument("--pressure-step",action="store_true",help="advance one static Young-Laplace step on square grids")
    p.add_argument("--surface-stress",action="store_true",help="include conservative facet stresses in the pressure comparison")
    p.add_argument("--match-work",action="store_true",help="include balanced forces corrected to match affine stress work")
    p.add_argument("--sharp-jump",action="store_true",help="include sharp centre-to-centre pressure jump and its analytic control")
    duration=p.add_mutually_exclusive_group()
    duration.add_argument("--end-time",type=float,help="common physical endpoint in seconds for the static comparison")
    duration.add_argument("--steps",type=int,default=1,help="matched stable projection steps in the static pressure comparison")
    args=p.parse_args()
    if args.end_time is not None and (not np.isfinite(args.end_time) or args.end_time<=0.):
        p.error("supply a positive finite physical endpoint")
    if args.steps<1 or min(args.cells)<8 or min(args.vertices)<8 or not all(0.<v<=2. for v in args.aspect):
        p.error("use at least eight cells and vertices and aspect ratios in (0,2]")
    results=([pressure_step(n,v,args.steps,end_time=args.end_time,surface_stress=args.surface_stress,match_work=args.match_work,sharp_jump=args.sharp_jump) for n in args.cells for v in args.vertices] if args.pressure_step else
             [run(n,v,a) for n in args.cells for v in args.vertices for a in args.aspect])
    print(json.dumps(results,indent=2,allow_nan=False))
