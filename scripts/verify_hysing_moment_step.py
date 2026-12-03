"""Check a cell moment balance on one frozen Case 2 MAC step against traced native polygons."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensorfvm.vof_plic import cut_centered_moments, moment_aligned_normal, moment_face_transfers, reconstruct, linear_half_face_velocities
if __package__:
    from .hysing_moment_repair import repair
    from .verify_hysing_featflow import records,SOURCE
    from .verify_hysing_reference_grid import polygon_cell_moments
    from .verify_hysing_native_moment_flux import terminal_solver
    from .verify_hysing_mac_characteristics import characteristic_step
else:
    from hysing_moment_repair import repair
    from verify_hysing_featflow import records,SOURCE
    from verify_hysing_reference_grid import polygon_cell_moments
    from verify_hysing_native_moment_flux import terminal_solver
    from verify_hysing_mac_characteristics import characteristic_step


def limit_fluxes(f,face_data,low_tangents=None):
    """Bound the high-order area correction with a shared limiter on each face."""
    low_f = f.clone()
    gain,loss = torch.zeros_like(f),torch.zeros_like(f)
    for axis,high,_,low in face_data:
        low_f -= low.diff(dim=axis)
        extra = high-low
        left = extra.narrow(axis,0,f.shape[axis])
        right = extra.narrow(axis,1,f.shape[axis])
        gain += left.clamp_min(0.)+(-right).clamp_min(0.)
        loss += (-left).clamp_min(0.)+right.clamp_min(0.)
    if bool(((low_f < -1.e-10) | (low_f > 1.+1.e-10)).any()):
        raise ValueError("upwind reference update exceeds the bounded-step range")
    def ratio(budget, demand):
        return torch.where(demand>0.,budget.clamp_min(0.)/demand.clamp_min(1e-300),1.).clamp_max(1.)
    add,remove = ratio(1.-low_f,gain),ratio(low_f,loss)
    limited = []
    for axis,high,tangent,low in face_data:
        extra = high-low
        interior = (slice(None),slice(1,-1)) if axis==1 else (slice(1,-1),slice(None))
        length = f.shape[axis]-1
        positive = remove.narrow(axis,0,length).minimum(add.narrow(axis,1,length))
        negative = add.narrow(axis,0,length).minimum(remove.narrow(axis,1,length))
        lam = torch.ones_like(extra)
        lam[interior] = torch.where(extra[interior]>0.,positive,torch.where(extra[interior]<0.,negative,1.))
        first = lam*tangent
        if low_tangents is not None:
            first += (1.-lam)*low_tangents[axis]
        limited.append((axis,low+lam*extra,first,low))
    return limited


def centre_affine_source(f, m, new, euler_m, u, v, cross, dt, h):
    """Crank-Nicolson update of the two coupled affine velocity sources."""
    scale = .5*dt/h
    xx,yy = scale*u.diff(dim=1),scale*v.diff(dim=0)
    xy,yx = scale*cross[1],scale*cross[0]
    dx,dy = (euler_m-m).unbind(-1)
    mass = .5*scale*(new-f)
    rx = mass*(u[:,:-1]+u[:,1:])+xx*dx+xy*dy
    ry = mass*(v[:-1]+v[1:])+yx*dx+yy*dy
    determinant = (1.-xx)*(1.-yy)-xy*yx
    if bool((determinant.abs()<1.e-12).any()):
        raise ValueError("singular affine phase velocity source at this time step")
    increment = torch.stack((((1.-yy)*rx+xy*ry)/determinant,
                             (yx*rx+(1.-xx)*ry)/determinant),dim=-1)
    return euler_m+increment


def trial(f,m,u,v,dt,h, *, compare_limiter=False, limited_fluxes=None, transport_donor_moment=False, uniform_residual=False, affine_velocity=False, affine_faces=False, affine_source=False, centroid_bands=False, anisotropic_bands=False):
    """Unsplit face balance with the phase velocity source evaluated at the start."""
    source = torch.zeros_like(m)
    faces = []
    low_tangents = {} if transport_donor_moment else None
    affine_faces = affine_faces or affine_velocity
    affine_source = affine_source or affine_velocity
    endpoints = linear_half_face_velocities(u,v,endpoints=True) if affine_faces or affine_source else None
    cross = {}
    for axis,speed in ((1,u),(0,v)):
        if affine_source:
            profile = endpoints[1-axis]
            transverse = profile[...,1]-profile[...,0]
            # Average opposing faces to obtain the transverse velocity gradient
            # at the cell centre. It is exact for every affine velocity field.
            cross[axis] = .5*(transverse.narrow(axis,0,f.shape[axis])+transverse.narrow(axis,1,f.shape[axis]))
        if affine_faces:
            displacement = endpoints[1-axis]*(dt/h)
        else:
            displacement = (speed*dt/h)[...,None].expand(*speed.shape,2)
        led = moment_face_transfers(f,m,displacement,axis=axis,uniform_residual=uniform_residual,centroid_bands=centroid_bands, anisotropic_bands=anisotropic_bands)
        interior = (slice(None),slice(1,-1)) if axis==1 else (slice(1,-1),slice(None))
        flux,tangent,low = (torch.zeros_like(speed) for _ in range(3))
        flux[interior] = led["positive"]-led["negative"]
        tangent[interior] = (led["positive_donor_moment"]-led["negative_donor_moment"])[...,axis]
        c = speed[interior]*dt/h
        low[interior] = c*torch.where(c>=0.,f.narrow(axis,0,f.shape[axis]-1),f.narrow(axis,1,f.shape[axis]-1))
        if low_tangents is not None:
            # The upwind area flux withdraws the same fraction of every
            # donor parcel. Its transverse moment uses that donor's centroid.
            mt = m[...,axis]
            transfer = torch.zeros_like(speed)
            transfer[interior] = c*torch.where(c>=0.,mt.narrow(axis,0,f.shape[axis]-1),
                                                mt.narrow(axis,1,f.shape[axis]-1))
            low_tangents[axis] = transfer
        velocity = .5*(speed.narrow(axis,0,f.shape[axis])+speed.narrow(axis,1,f.shape[axis]))*f
        source[...,1-axis] = dt/h*(velocity+speed.diff(dim=axis)*m[...,1-axis])
        if affine_source:
            source[...,1-axis] += (dt/h)*cross[axis]*m[...,axis]
        faces.append((axis,flux,tangent,low))
    def update(face_data):
        new,updated = f.clone(),m+source
        for axis,flux,tangent,_ in face_data:
            new -= flux.diff(dim=axis)
            updated[...,1-axis] -= .5*(flux.narrow(axis,0,f.shape[axis])+flux.narrow(axis,1,f.shape[axis]))
            updated[...,axis] -= tangent.diff(dim=axis)
        return new,updated
    high = update(faces)
    if not compare_limiter and limited_fluxes is None:
        return high
    bounded_faces = limit_fluxes(f,faces,low_tangents)
    if limited_fluxes is not None:
        limited_fluxes.update({axis:flux for axis,flux,_,_ in bounded_faces})
    limited = update(bounded_faces)
    new,euler_m = limited
    if affine_source:
        return high,limited,(new,centre_affine_source(f,m,new,euler_m,u,v,cross,dt,h))
    centred = euler_m.clone()
    for axis,speed in ((1,u),(0,v)):
        # Trapezoidal velocity source on a linear MAC cell, solved implicitly
        # for that component of the new first moment.
        courant = .25*dt/h*(speed.narrow(axis,0,f.shape[axis])+speed.narrow(axis,1,f.shape[axis]))
        slope = .5*dt/h*speed.diff(dim=axis)
        delta = courant*(new-f)+slope*(euler_m[...,1-axis]-m[...,1-axis])
        centred[...,1-axis] += delta/(1.-slope)
    return high,limited,(new,centred)


def refined_traces(traces,spacing,*,multiple=1):
    output=[]
    for trace in traces:
        vertices=np.asarray(trace)
        parts=[]
        for start,end in zip(vertices,np.roll(vertices,-1,axis=0)):
            k=multiple*max(1,int(np.ceil(np.linalg.norm(end-start)/spacing)))
            parts.append(start+np.arange(k)[:,None]/k*(end-start))
        output.append(np.concatenate(parts))
    return output


def moved_traces(traces,u,v,h,dt,spacing):
    return [characteristic_step(p,u,v,h,h,dt).tolist() for p in refined_traces(traces,spacing)]


def run(directory,n,repair_moments=False,closest=False,donor_control=False):
    solver=terminal_solver(n)
    h=solver.dx
    u,v=solver.u,solver.v
    dt0=min(solver.stable_time_step(),.45*h/max(float(u.abs().max()),float(v.abs().max())))
    output={}
    for name,_,traces,hashes in records(directory,2):
        f,m=polygon_cell_moments(traces,solver.nx,solver.ny,h,h)
        normal,_=reconstruct(1.-f,plane_tolerance=0.)
        single=cut_centered_moments(f,-normal)
        rows=[]
        for factor in (1.,.5,.25):
            dt=factor*dt0
            reference=[]
            for subdivisions in (4,8):
                lines=moved_traces(traces,u.numpy(),v.numpy(),h,dt,h/subdivisions)
                reference.append(polygon_cell_moments(lines,solver.nx,solver.ny,h,h))
            (coarse,cm),(ex,em)=reference
            methods={}
            for label,initial_m in (("youngs",single),("native_moments",m)):
                unlimited,limited,centred=trial(f,initial_m,u,v,dt,h,compare_limiter=True)
                variants=[(label,unlimited),(label+"_limited",limited),(label+"_centred",centred)]
                if donor_control and label=="native_moments":
                    *_, donor = trial(f,initial_m,u,v,dt,h,compare_limiter=True,transport_donor_moment=True)
                    variants.append((label+"_donor_tangent",donor))
                if repair_moments and label=="native_moments" and factor==1.:
                    phase,before=centred
                    corrected,levels,pending=repair(phase.clamp(0.,1.),before,closest=closest)
                    diff=corrected-before
                    correction=dict(closest=closest,levels=levels,pending_cells=pending,
                                    changed_cells=int((diff.abs().amax(-1)>1e-12).sum()),
                                    aggregate_correction_m3=(diff.sum((0,1))*h**3).tolist(),
                                    total_abs_correction_m3=float(diff.abs().sum())*h**3)
                    variants.append((label+"_repaired",(phase,corrected)))
                for method,(new,updated) in variants:
                    bounded=new.clamp(0.,1.)
                    direction=moment_aligned_normal(bounded,updated,normal)
                    extreme=cut_centered_moments(bounded,direction).norm(dim=-1)
                    excess=(updated.norm(dim=-1)-extreme).clamp_min(0.)
                    methods[method]=dict(infeasible_moment_excess_m3=float(excess.sum())*h**3,
                                    infeasible_moment_cells=int((excess>1.e-12).sum()),
                                    area_l1_m2=float(abs(new-ex).sum())*h*h,
                                    moment_increment_l1_m3=float(abs(updated-initial_m-(em-m)).sum())*h**3,
                                    area_drift_m2=float((new-f).sum())*h*h,
                                    below_zero_m2=float((-new).clamp_min(0.).sum())*h*h,
                                    above_capacity_m2=float((new-1.).clamp_min(0.).sum())*h*h)
            if repair_moments and factor==1.:
                methods["native_moments_repaired"]["repair"]=correction
            rows.append(dict(dt_s=dt,polygon_refinement_area_l1_m2=float(abs(ex-coarse).sum())*h*h,
                             polygon_refinement_moment_l1_m3=float(abs(em-cm).sum())*h**3,
                             traced_polygon_area_drift_m2=float((ex-f).sum())*h*h,methods=methods))
        output[name]=dict(files_sha256=hashes,runs=rows)
    return dict(cpd=n,source=SOURCE,velocity_time_s=solver.time,groups=output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32])
    parser.add_argument("--repair-moments",action="store_true",help="test conservative block repair at the full trial step")
    parser.add_argument("--closest-repair",action="store_true",help="minimize squared moment changes within feasible repair blocks")
    parser.add_argument("--donor-tangent",action="store_true",help="compare transverse upwind donor moment on limited faces")
    args=parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,args.repair_moments or args.closest_repair,args.closest_repair,args.donor_tangent) for n in args.cpd],indent=2,allow_nan=False))
