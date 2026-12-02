"""Test balanced MAC surface forces against exact affine virtual work on a rotated ellipse."""
import argparse
import json

import numpy as np
from tensorfvm.two_phase_vof import balanced_csf_face_forces,facet_surface_stress_forces

if __package__:
    from .hysing_capillary_work import matched_forces
    from .verify_ellipse_facet_curvature import ellipse_arcs
    from .verify_hysing_reference_grid import polygon_cell_moments
else:
    from hysing_capillary_work import matched_forces
    from verify_ellipse_facet_curvature import ellipse_arcs
    from verify_hysing_reference_grid import polygon_cell_moments


def analytic_work(radii,angle,order):
    """Integral of x_i f_j at unit surface tension, equal to minus integral of t_i t_j ds."""
    nodes,weights=np.polynomial.legendre.leggauss(order)
    # Split into quadrants so the quadrature also resolves eccentric tips.
    t=(np.arange(4)[:,None]+.5)*np.pi/2+(np.pi/4)*nodes
    dx,dy=-radii[0]*np.sin(t),radii[1]*np.cos(t)
    tx=np.cos(angle)*dx-np.sin(angle)*dy
    ty=np.sin(angle)*dx+np.cos(angle)*dy
    tangent=np.stack((tx,ty),axis=-1)
    return -np.einsum("qki,qkj,qk,k->ij",tangent,tangent,1./np.hypot(dx,dy),weights)*(np.pi/4)


def mac_work(fx,fy,h):
    """Sum net force and its first moment using the actual staggered face coordinates."""
    y,x=np.indices(fx.shape)
    locations_x=((x+1)*h-.487,(y+.5)*h-.493)
    y,x=np.indices(fy.shape)
    locations_y=((x+.5)*h-.487,(y+1)*h-.493)
    moment=np.array([[np.sum(locations_x[k]*fx),np.sum(locations_y[k]*fy)] for k in range(2)])*h*h
    return np.array([fx.sum(),fy.sum()])*h*h,moment


def run(n,ratio,angle_deg):
    radii=(.28,.28/ratio)
    angle=np.deg2rad(angle_deg)
    points,_,_=ellipse_arcs(n,radii,angle)
    boundary=points(np.arange(4096)*2.*np.pi/4096.)
    h=1./n
    gas,m=polygon_cell_moments([boundary.tolist()],n,n,h,h)
    exact=analytic_work(radii,angle,32)
    arms={}
    for radius in (2,1):
        for weighted in (False,True):
            fx,fy=balanced_csf_face_forces(1.-gas,1.,h,h,curvature="component_facet",phase_moments=-m,
                       align_moment_normals=True,facet_radius=radius,mixed_cell_weighting=weighted)
            if radius==2 and not weighted:
                base=(fx,fy)
            net,observed=mac_work(fx.numpy(),fy.numpy(),h)
            arms[f"radius{radius}_{'mixed' if weighted else 'mean'}"]=dict(net_force_per_sigma=net.tolist(),
                       torque_per_sigma_m=float(observed[0,1]-observed[1,0]),work_per_sigma_m=observed.tolist(),
                       relative_work_error=float(np.linalg.norm(observed-exact)/np.linalg.norm(exact)))
    for name,moments in (("stress_elvira",None),("stress_aligned",-m)):
        fx,fy=facet_surface_stress_forces(1.-gas,1.,h,h,phase_moments=moments,align_moment_normals=moments is not None)
        net,observed=mac_work(fx.numpy(),fy.numpy(),h)
        if name=="stress_aligned":
            target=(fx,fy)
        arms[name]=dict(net_force_per_sigma=net.tolist(),torque_per_sigma_m=float(observed[0,1]-observed[1,0]),
                        work_per_sigma_m=observed.tolist(),relative_work_error=float(np.linalg.norm(observed-exact)/np.linalg.norm(exact)))
    corrected=matched_forces(1.-gas,base,target,h,h)
    net,observed=mac_work(*(f.numpy() for f in corrected),h)
    arms["matched_work"]=dict(net_force_per_sigma=net.tolist(),torque_per_sigma_m=float(observed[0,1]-observed[1,0]),
                               work_per_sigma_m=observed.tolist(),relative_work_error=float(np.linalg.norm(observed-exact)/np.linalg.norm(exact)),
                               relative_correction_l1=float(sum((a-b).abs().sum() for a,b in zip(corrected,base))/sum(f.abs().sum() for f in base)))
    return dict(cells=n,axis_ratio=ratio,angle_deg=angle_deg,analytic_work_per_sigma_m=exact.tolist(),
                quadrature_change_m=float(np.max(abs(exact-analytic_work(radii,angle,16)))),methods=arms)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells",nargs="+",type=int,default=[32,64,128])
    p.add_argument("--ratios",nargs="+",type=float,default=[1.,2.,4.])
    p.add_argument("--angles",nargs="+",type=float,default=[0.,31.])
    args=p.parse_args()
    if min(args.cells)<8 or not all(np.isfinite(r) and r>=1. for r in args.ratios) or not all(np.isfinite(args.angles)):
        p.error("use at least eight cells, positive finite axis ratios of at least one and finite angles")
    print(json.dumps([run(n,r,angle) for n in args.cells for r in args.ratios for angle in args.angles],indent=2,allow_nan=False))
