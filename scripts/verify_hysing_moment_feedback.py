"""Feed phase fluxes into dual momentum transport and projection during Hysing breakup."""
import argparse
import json
from pathlib import Path

import torch
from tensorfvm.two_phase_solver import TwoPhaseSolver, _limit_dual_momentum_flux
from tensorfvm.two_phase_vof import balanced_csf_face_forces,facet_surface_stress_forces
from tensorfvm.twophase_gap import make_hysing_solver

if __package__:
    from .verify_hysing_component_mass import component_inventory
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_moment_history import plic_moments
    from .verify_hysing_moment_step import trial
    from .verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments
else:
    from verify_hysing_component_mass import component_inventory
    from hysing_moment_repair import repair
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_moment_history import plic_moments
    from verify_hysing_moment_step import trial
    from verify_hysing_reference_grid import fraction_overlap, polygon_cell_moments


def dual_donor_increment(field,component,mass_x,mass_y,new_density,*,corrected=False):
    """Transport momentum with the same integrated mass transfers as dual density."""
    if component==1:
        centre=field[:,1:-1]
        west,east=field[:,:-2],field[:,2:]
        south=torch.cat((centre[:1],centre[:-1]),0)
        north=torch.cat((centre[1:],centre[-1:]),0)
        qx=.5*(mass_x[:,:-1]+mass_x[:,1:])
        qy=.5*(mass_y[:,:-1]+mass_y[:,1:])
    else:
        centre=field[1:-1,:]
        south,north=field[:-2,:],field[2:,:]
        west=torch.cat((centre[:,:1],centre[:,:-1]),1)
        east=torch.cat((centre[:,1:],centre[:,-1:]),1)
        qx=.5*(mass_x[:-1,:]+mass_x[1:,:])
        qy=.5*(mass_y[:-1,:]+mass_y[1:,:])
    incoming=(qx[:,:-1].clamp_min(0.)*(west-centre)-qx[:,1:].clamp_max(0.)*(east-centre)
              +qy[:-1,:].clamp_min(0.)*(south-centre)-qy[1:,:].clamp_max(0.)*(north-centre))
    increment=incoming/new_density
    if corrected:
        donor=centre+increment
        fluxes=(qy,qx)
        # Both orders start from the same unsplit donor balance. Averaging
        # their bounded, conservative corrections preserves both properties.
        correction=torch.zeros_like(donor)
        for first,second in ((0,1),(1,0)):
            delta=_limit_dual_momentum_flux(centre,donor,new_density,fluxes[first],first)
            delta+=_limit_dual_momentum_flux(centre,donor+delta,new_density,fluxes[second],second)
            correction+=.5*delta
        increment+=correction
    return increment


class FeedbackSolver(TwoPhaseSolver):
    mode = "baseline"
    moments = None
    corrected = False
    moment_curvature = False
    align_moment_normals = False

    def _advect_vof(self,dt):
        if self.mode!="moments":
            return super()._advect_vof(dt)
        fluxes={}
        _,_,(raw,target)=trial(1.-self.alpha,self.moments,self.u,self.v,dt,self.dx,limited_fluxes=fluxes)
        gas=raw.clamp(0.,1.)
        moments,_,pending=repair(gas,target,closest=True)
        if pending:
            raise ValueError(f"unresolved phase moment constraints in {pending} cells")
        self.plic_flux_ledger.update(gas_flux_x=fluxes[1],gas_flux_y=fluxes[0])
        self.alpha=1.-gas
        self.moments=moments
        self._update_properties()

    def _csf_face_forces(self):
        if self.mode!="moments" or not self.moment_curvature:
            return super()._csf_face_forces()
        if self.tp.csf_balance=="facet_stress":
            return facet_surface_stress_forces(self.alpha,self.props.sigma,self.dx,self.dy,
                    phase_moments=-self.moments,align_moment_normals=self.align_moment_normals)
        return balanced_csf_face_forces(self.alpha,self.props.sigma,self.dx,self.dy,
            smoothing=self.tp.csf_smoothing,curvature=self.tp.csf_curvature,
            right_angle_sidewalls=self.tp.csf_right_angle_sidewalls,
            mixed_cell_weighting=self.tp.csf_mixed_cell_weighting,phase_moments=-self.moments,
            align_moment_normals=self.align_moment_normals,facet_radius=self.tp.csf_facet_radius)

    def _mass_transport_step(self,dt):
        previous=self.moments
        try:
            return super()._mass_transport_step(dt)
        except Exception:
            self.moments=previous
            raise

    def _plic_momentum_increment(self,u,v,dt,rho_u,rho_v):
        if self.mode=="baseline":
            return super()._plic_momentum_increment(u,v,dt,rho_u,rho_v)
        liquid,gas=self.tp.rho_liquid,self.tp.rho_gas
        gx,gy=(self.plic_flux_ledger[k] for k in ("gas_flux_x","gas_flux_y"))
        mx=liquid*(u*(dt/self.dx)-gx)+gas*gx
        my=liquid*(v*(dt/self.dy)-gy)+gas*gy
        return (dual_donor_increment(u,1,mx,my,rho_u,corrected=self.corrected),
                dual_donor_increment(v,0,mx,my,rho_v,corrected=self.corrected))


def fragment_areas(gas,h):
    """Report detached gas and the gas below the observation threshold separately."""
    rows=component_inventory(1.-gas,h,h,(.01,.1,.5),4)
    return [dict(threshold=row["threshold"],count=len(row["components"]),
                 detached_m2=sum(c["area_m2"] for c in row["components"][1:]),
                 excluded_m2=row["excluded_gas_m2"]) for row in rows]


def run(directory,n,start,corrected=False,moment_curvature=False,align_moment_normals=False,facet_radius=2,surface_stress=False):
    import copy
    base=make_hysing_solver(2,n,"plic",solver_type=FeedbackSolver,mass_momentum=True,conservative_stress=True,
                            harmonic_vertex=True,flux_corrected_momentum=True,implicit_viscous_stress=True,
                            pressure_preconditioner="amg")
    for boundary in (1.5,2.,2.5):
        if boundary<=start:
            advance(base,boundary)
            if boundary==1.5:
                base.tp.csf_curvature="component_facet"
    while base.time<start:
        base.step(min(start-base.time,base.stable_time_step()))
    solvers={key:copy.deepcopy(base) for key in ("baseline","plic_donor","moments")}
    for key,s in solvers.items():
        s.mode=key
        s.corrected=corrected
        s.moment_curvature=moment_curvature or align_moment_normals
        s.align_moment_normals=align_moment_normals
        if key=="moments":
            s.tp.csf_facet_radius=facet_radius
            if surface_stress:
                s.tp.csf_balance="facet_stress"
    solvers["moments"].moments=plic_moments(base.alpha)
    reference={g:(polygon_cell_moments(traces,base.nx,base.ny,base.dx,base.dy),hashes)
               for g,_,traces,hashes in records(directory,2)}
    steps=0
    peak_divergence=dict.fromkeys(solvers,0.)
    while solvers["baseline"].time<3.:
        dt=min(3.-solvers["baseline"].time,*(s.stable_time_step() for s in solvers.values()))
        for key,s in solvers.items():
            step=s.step(dt)
            peak_divergence[key]=max(peak_divergence[key],step["continuity"])
        steps+=1
    output={}
    for key,s in solvers.items():
        f=1.-s.alpha
        m=s.moments if key=="moments" else plic_moments(s.alpha)
        errors={g:dict(area_l1_m2=float((f-a).abs().sum())*s.dx**2,
                       moment_l1_m3=float((m-b).abs().sum())*s.dx**3,
                       skirt=fraction_overlap(f,a,s.dx,s.dy)["skirt"]) for g,((a,b),_) in reference.items()}
        output[key]=dict(errors=errors,fragments=fragment_areas(f,s.dx),peak_divergence_per_s=peak_divergence[key],
                         gas_area_delta_m2=float((base.alpha-s.alpha).sum())*s.dx**2,
                         max_velocity_difference_from_baseline_m_s=max(float((getattr(s,k)-getattr(solvers["baseline"],k)).abs().max()) for k in ("u","v")))
    return dict(cpd=n,surface_stress=surface_stress,facet_radius=facet_radius,corrected_momentum=corrected,moment_curvature=moment_curvature or align_moment_normals,aligned_normals=align_moment_normals,start_s=start,end_s=solvers["baseline"].time,steps=steps,methods=output,
                source=SOURCE,reference_fragments={g:fragment_areas(r[0][0],base.dx) for g,r in reference.items()},
                files_sha256={g:r[1] for g,r in reference.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,default=16)
    parser.add_argument("--start",type=float,default=2.95)
    parser.add_argument("--corrected-momentum",action="store_true",help="apply bounded dual flux correction in both experimental branches")
    parser.add_argument("--moment-curvature",action="store_true",help="orient surface tension facets with the transported phase moments")
    parser.add_argument("--aligned-moment-curvature",action="store_true",help="weight the moment orientation by its alignment with ELVIRA")
    parser.add_argument("--facet-radius",type=int,choices=(1,2),default=2,help="curvature fit radius in the phase-moment branch")
    parser.add_argument("--surface-stress",action="store_true",help="use the conservative facet stress in the phase-moment branch")
    args=parser.parse_args()
    if args.cpd<8 or args.cpd%8 or not 1.5<=args.start<3.:
        parser.error("use a multiple of eight cells per diameter and a start time in [1.5,3)")
    print(json.dumps(run(args.directory,args.cpd,args.start,args.corrected_momentum,args.moment_curvature,args.aligned_moment_curvature,args.facet_radius,args.surface_stress),indent=2,allow_nan=False))
