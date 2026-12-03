"""Intersect original Hysing polygons with swept faces of the computed terminal MAC velocity."""
import argparse
import json
from pathlib import Path

import numpy as np
from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.vof_plic import cut_centered_moments, linear_half_face_velocities, moment_face_transfers, reconstruct
if __package__:
    from .verify_hysing_featflow import records, SOURCE
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_reference_grid import polygon_cell_moments, reference_slabs
else:
    from verify_hysing_featflow import records, SOURCE
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_reference_grid import polygon_cell_moments, reference_slabs


def native_flux(traces, edges, spacing, axis):
    """Integrate native gas in both signed swept regions with independent slab quadrature."""
    if axis==0:
        traces = [np.asarray(p)[:,::-1].tolist() for p in traces]
        edges = edges.transpose(1,0,2)
    ny, staggered, _ = edges.shape
    fields = np.zeros((2,ny,staggered-2,3))
    for j,lo,hi,left,right in reference_slabs(traces,ny,spacing,spacing):
        mid = .5*(lo+hi)/spacing
        half = .5*(hi-lo)/spacing
        # A frozen face can sweep at most one cell on either side.
        first = max(1,int(np.floor(left[0]/spacing-abs(left[1])*half)))
        last = min(staggered-2,int(np.ceil(right[0]/spacing+abs(right[1])*half)))
        faces = np.arange(first,last+1)
        if faces.size==0:
            continue
        gradient = edges[j,faces,1]-edges[j,faces,0]
        speed = edges[j,faces,0]+(mid-j)*gradient
        l,r = left[0]/spacing-faces,right[0]/spacing-faces
        # Four affine x-limits in coordinates centred on the face and slab.
        lines = [(l,left[1]),(r,right[1]),(0.,0.),(-speed,-gradient)]
        zero = np.zeros_like(speed)
        levels = [zero-half,zero+half]
        for i,(p,g) in enumerate(lines):
            for q,k in lines[:i]:
                delta = g-k
                root = np.divide(q-p,delta,out=zero.copy(),where=delta!=0.)
                levels.append(np.where(delta!=0.,root,-half).clip(-half,half))
        cuts = np.sort(np.stack(levels),axis=0)
        centre,radius = .5*(cuts[1:]+cuts[:-1]),.5*(cuts[1:]-cuts[:-1])
        for t in (centre-radius/np.sqrt(3.),centre+radius/np.sqrt(3.)):
            xl,xr,slant = l+left[1]*t,r+right[1]*t,-speed-gradient*t
            for k,(a,b) in enumerate(((np.maximum(xl,slant),np.minimum(xr,0.)),
                                      (np.maximum(xl,0.),np.minimum(xr,slant)))):
                area = radius*np.maximum(b-a,0.)
                values = (area,area*(.5*(a+b)+(.5 if k==0 else -.5)),area*(mid-j-.5+t))
                fields[k,j,faces-1] += np.stack([v.sum(axis=0) for v in values],axis=-1)
    if axis==0:
        return fields.transpose(0,2,1,3)[...,[0,2,1]]
    return fields


def terminal_solver(n):
    s=make_hysing_solver(2,n,"plic",mass_momentum=True,conservative_stress=True,harmonic_vertex=True,
                         flux_corrected_momentum=True,implicit_viscous_stress=True,pressure_preconditioner="amg")
    advance(s,1.5)
    s.tp.csf_curvature="component_facet"
    advance(s,3.)
    return s


def run(directory,n, *, centroid_bands=False, anisotropic_bands=False):
    return measure_flux(directory, terminal_solver(n), centroid_bands=centroid_bands, anisotropic_bands=anisotropic_bands)


def measure_flux(directory, s, *, centroid_bands=False, anisotropic_bands=False):
    h=s.dx
    u,v=linear_half_face_velocities(s.u,s.v,endpoints=True)
    dt=min(s.stable_time_step(),.45*h/max(float(u.abs().max()),float(v.abs().max())))
    groups={}
    for g,_,traces,hashes in records(directory,2):
        gas,moments=polygon_cell_moments(traces,s.nx,s.ny,h,h)
        normal,_=reconstruct(1.-gas,plane_tolerance=0.)
        single=cut_centered_moments(gas,-normal)
        rows=[]
        for axis,edges in ((1,u*dt/h),(0,v*dt/h)):
            exact=native_flux(traces,edges.numpy(),h,axis)
            methods = [("youngs", single), ("moments", moments)]
            if centroid_bands or anisotropic_bands:
                methods.append(("centroid_bands", moments))
            if anisotropic_bands:
                methods.append(("anisotropic_bands", moments))
            for name,m in methods:
                flux=moment_face_transfers(gas,m,edges,axis=axis,detect_bands=name=="moments",
                                           centroid_bands=name=="centroid_bands", anisotropic_bands=name=="anisotropic_bands")
                for k,sign in enumerate(("positive","negative")):
                    values=np.concatenate((flux[sign].numpy()[...,None],flux[sign+"_donor_moment"].numpy()),axis=-1)
                    diff=abs(values-exact[k])
                    donor=[slice(None),slice(None)]
                    donor[axis]=slice(None,-1) if k==0 else slice(1,None)
                    phase=gas.numpy()[tuple(donor)]
                    mixed=(phase>1.e-12)&(phase<1.-1.e-12)
                    rows.append(dict(axis=axis,sign=sign,method=name,
                                     native_mixed_transfer_m2=float(exact[k,...,0][mixed].sum())*h*h,
                                     mixed_area_l1_m2=float(diff[...,0][mixed].sum())*h*h,
                                     mixed_donor_moment_l1_m3=(diff[...,1:][mixed].sum(axis=0)*h**3).tolist(),
                                     max_cell_area_error=float(diff[...,0].max())))
        groups[g]=dict(files_sha256=hashes,runs=rows)
    return dict(cpd=s.nx//2,source=SOURCE,velocity_time_s=s.time,trial_dt_s=dt,groups=groups)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32,64])
    parser.add_argument("--anisotropic-bands", action="store_true", help="also test covariance-weighted centroid bands")
    parser.add_argument("--centroid-bands", action="store_true", help="also test moment-preserving centroid-oriented strips")
    args=parser.parse_args()
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    print(json.dumps([run(args.directory,n,centroid_bands=args.centroid_bands, anisotropic_bands=args.anisotropic_bands) for n in args.cpd],indent=2,allow_nan=False))
