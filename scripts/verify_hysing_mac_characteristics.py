"""Trace Hysing marked gas along analytic characteristics of each frozen MAC field."""
import argparse
import json
from pathlib import Path

import numpy as np
from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.vof_plic import cut_centered_moments, reconstruct
if __package__:
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_material_transport import gas_markers, transport, marker_region_overlaps, mac_velocity
    from .verify_hysing_featflow import records, SOURCE
else:
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_material_transport import gas_markers, transport, marker_region_overlaps, mac_velocity
    from verify_hysing_featflow import records, SOURCE


def characteristic_step(points,u,v,dx,dy,dt, *, unresolved=None):
    """Integrate the cellwise normal-linear MAC field until each face crossing."""
    p = np.array(points,dtype=float,copy=True)
    if dt < 0. or dx <= 0. or dy <= 0. or not np.isfinite([dt,dx,dy]).all():
        raise ValueError("use positive grid spacings and a nonnegative finite duration")
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("supply finite two-dimensional marker coordinates")
    if u.ndim != 2 or v.shape != (u.shape[0]+1,u.shape[1]-1):
        raise ValueError("supply matching staggered MAC velocity arrays")
    if unresolved is not None and (unresolved.shape != (len(p),) or unresolved.dtype != bool):
        raise ValueError("unresolved flags must be a boolean array with one entry per marker")
    ny,nx = u.shape[0],v.shape[1]
    size = np.array([nx,ny])
    spacing = np.array([dx,dy])
    if np.any(p<0.) or np.any(p>spacing*size):
        raise ValueError("initial markers must be inside the MAC box")
    cell = np.minimum(np.floor(p/spacing).astype(int),size-1)
    remaining = np.full(len(p),dt)
    active = np.flatnonzero(remaining>0.)
    # Tangential velocity jumps across MAC faces can circulate markers very
    # close to a vertex. Bound work per marker and account for the affected
    # area explicitly when a caller permits a midpoint continuation.
    limit = 32 + 4*int(np.ceil(dt*(np.abs(u).max()/dx+np.abs(v).max()/dy)))
    def finish_unresolved(indices):
        if not len(indices):
            return
        if unresolved is None:
            raise ArithmeticError("unresolved characteristic at a MAC corner")
        unresolved[indices] = True
        delta = remaining[indices,None]
        start = p[indices]
        mid = start+.5*delta*mac_velocity(start,u,v,dx,dy)
        p[indices] = start+delta*mac_velocity(mid,u,v,dx,dy)
        remaining[indices] = 0.
    for event in range(limit+1):
        if not active.size:
            break
        if event==limit:
            finish_unresolved(active)
            break
        i,j = cell[active].T
        origin = cell[active]*spacing
        left = np.column_stack((u[j,i],v[j,i]))
        right = np.column_stack((u[j,i+1],v[j+1,i]))
        slope = (right-left)/spacing
        offset = p[active]-origin
        speed = left+slope*offset
        sign = np.sign(speed).astype(int)
        towards = np.where(sign>0,right,left)
        distance = np.where(sign>0,spacing-offset,-offset)
        # A stagnation point strictly before or on the face takes infinite time.
        reachable = (sign*towards>0.) & (speed!=0.)
        travel = np.full_like(speed,np.inf)
        linear = reachable & (slope==0.)
        travel[linear] = distance[linear]/speed[linear]
        exponential = reachable & (slope!=0.)
        ratio = np.zeros_like(speed)
        ratio[exponential] = distance[exponential]*slope[exponential]/speed[exponential]
        good = exponential & (ratio>-.5)
        travel[good] = np.log1p(ratio[good])/slope[good]
        small = exponential & ~good
        travel[small] = (np.log(abs(towards[small]))-np.log(abs(speed[small])))/slope[small]
        travel = np.maximum(travel,0.)
        step = np.minimum(remaining[active],travel.min(axis=1))
        z = slope*step[:,None]
        scale = np.ones_like(z)
        np.divide(np.expm1(z),z,out=scale,where=z!=0.)
        updated = p[active]+speed*step[:,None]*scale
        hit = travel<=step[:,None]
        p[active] = np.where(hit,origin+np.where(sign>0,spacing,0.),updated)
        remaining[active] -= step
        cell[active] += hit*sign
        live = remaining[active]>0.
        if np.any((cell[active][live]<0) | (cell[active][live]>=size)):
            raise ValueError("a characteristic crossed an open domain boundary")
        ambiguous = (step==0.) & live & (hit.sum(axis=1)>1)
        finish_unresolved(active[ambiguous])
        active = active[live & ~ambiguous]
    return p


def marker_fields(points, weights, shape, h):
    """Accumulate phase fractions and centred moments from weighted material points."""
    ny,nx = shape
    local = points/h
    i,j = np.minimum(np.floor(local).astype(int),[nx-1,ny-1]).T
    idx = j*nx+i
    def accumulate(values):
        return np.bincount(idx,weights=values,minlength=nx*ny).reshape(ny,nx)/h**2
    gas = accumulate(weights)
    moment = np.stack([accumulate(weights*(local[:,k]-axis-.5)) for k,axis in enumerate((i,j))],axis=-1)
    return gas,moment


def cell_observation(points, weights, solver, plic_moments):
    h = solver.dx
    gas,moment = marker_fields(points,weights,solver.alpha.shape,h)
    mixed = (solver.alpha.numpy()>1.e-12)&(solver.alpha.numpy()<1.-1.e-12)
    return dict(skirt_m2=float(weights[points[:,1]<.8125].sum()),
                centroid_m=np.average(points,axis=0,weights=weights).tolist(),
                gas_l1_per_area=float(abs(gas-(1.-solver.alpha.numpy())).sum()*h*h/weights.sum()),
                mixed_moment_l1_per_area=float(abs(moment-plic_moments)[mixed].sum()*h*h/weights.sum()),
                excess_above_cell_capacity_m2=float(np.maximum(gas-1.,0.).sum()*h*h))


def run(directory,n,subdivisions):
    s=make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,harmonic_vertex=True,
                         flux_corrected_momentum=True,implicit_viscous_stress=True,pressure_preconditioner="amg")
    advance(s,1.5)
    s.tp.csf_curvature="component_facet"
    advance(s,2.)
    states={}
    for m in subdivisions:
        p,w=gas_markers(s.alpha,s.dx,s.dy,m)
        states[m] = [p,p.copy(),w,np.zeros(len(w),dtype=bool)]
    samples=[]
    for end in (2.,2.25,2.5,2.75,3.):
        while s.time<end:
            dt=min((2.5 if end<=2.5 else 3.)-s.time,s.stable_time_step())
            u,v=s.u.numpy(),s.v.numpy()
            for state in states.values():
                state[0]=characteristic_step(state[0],u,v,s.dx,s.dy,dt,unresolved=state[3])
                state[1]=transport(state[1],u,v,s.dx,s.dy,dt,1)
            s.step(dt)
        normal,_=reconstruct(s.alpha,plane_tolerance=0.)
        plic=-cut_centered_moments(s.alpha,normal).numpy()
        obs=[]
        for m,(p,q,w,flags) in states.items():
            obs.append(dict(subdivisions=m,characteristic=cell_observation(p,w,s,plic),midpoint=cell_observation(q,w,s,plic),
                            unresolved_path_area_m2=float(w[flags].sum()),
                            rms_path_difference_m=float(np.sqrt(np.average(((p-q)**2).sum(axis=1),weights=w)))))
        samples.append(dict(time_s=s.time,plic_skirt_m2=float((1.-s.alpha[:round(.8125/s.dy)]).sum())*s.dx*s.dy,observations=obs))
    overlaps={}
    for method,index in (("characteristic",0),("midpoint",1)):
        meshes={(m,1):[state[index],state[2],None] for m,state in states.items()}
        refs=((g,dict(source=SOURCE,files_sha256=hashes),traces) for g,_,traces,hashes in records(directory,2))
        overlaps[method]=marker_region_overlaps(meshes,refs)
    return dict(cpd=n,samples=samples,terminal_overlap=overlaps)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32])
    parser.add_argument("--subdivisions",type=int,nargs="+",default=[2,4])
    args=parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd) or min(args.subdivisions)<1:
        parser.error("use positive quadrature subdivisions and positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,args.subdivisions) for n in args.cpd],indent=2,allow_nan=False))
