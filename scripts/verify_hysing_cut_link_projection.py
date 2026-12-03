"""Project a gravity impulse using arithmetic or interface-resolved link density."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
from tensorfvm.vof_plic import reconstruct
if __package__:
    from .hysing_initial_potential import interior_solution, interior_acceleration
    from .verify_hysing_impulse_field import disk_nodes, vector_rms
    from .verify_hysing_face_impulse_control import sample_faces
else:
    from hysing_initial_potential import interior_solution, interior_acceleration
    from verify_hysing_impulse_field import disk_nodes, vector_rms
    from verify_hysing_face_impulse_control import sample_faces


def plic_links(alpha):
    normal, offset = reconstruct(alpha)
    nx, ny = normal.numpy().transpose(2,0,1)
    def half_interval(direction, transverse, lo):
        rhs = offset.numpy() - .5*transverse
        cut = np.clip(rhs/np.where(direction!=0,direction,1.),lo,lo+.5)
        parallel = np.where(rhs==0,.25,np.where(rhs>0,.5,0.))
        return np.where(direction>0,cut-lo,np.where(direction<0,lo+.5-cut,parallel))
    return (half_interval(nx,ny,.5)[:,:-1]+half_interval(nx,ny,0.)[:,1:],
            half_interval(ny,nx,.5)[:-1]+half_interval(ny,nx,0.)[1:])


def circle_links(n):
    h = .5/n
    y,x = np.indices((4*n,2*n))
    x,y = (x+.5)*h-.5,(y+.5)*h-.5
    def fraction(start, transverse):
        half = np.sqrt(np.maximum(.25**2-transverse**2,0.))
        return 1-np.maximum(0., np.minimum(start+h,half)-np.maximum(start,-half))/h
    return fraction(x[:,:-1],y[:,:-1]),fraction(y[:-1],x[:-1])


def projection(alpha_links, rho_liquid, rho_gas, h, gravity):
    """Conservative MAC finite-volume projection from rest on a sealed square-cell grid."""
    fu, fv = alpha_links
    ny,nx = fu.shape[0],fv.shape[1]
    u, v = np.zeros((ny,nx+1)),np.zeros((ny+1,nx))
    v[1:-1] = -gravity
    ids = np.arange(ny*nx).reshape(ny,nx)
    left = np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()]
    right = np.r_[ids[:,1:].ravel(),ids[1:].ravel()]
    bu,bv = [1/(rho_gas+(rho_liquid-rho_gas)*f) for f in (fu,fv)]
    conductance = np.r_[bu.ravel(),bv.ravel()]
    matrix = coo_matrix((np.tile(conductance,4)*np.repeat([1,1,-1,-1],len(left)),
                         (np.r_[left,right,left,right],np.r_[left,right,right,left])),
                        shape=(nx*ny,nx*ny)).tocsr()
    solve = splu(matrix[1:,1:].tocsc()).solve
    for _ in range(2):
        # A residual correction avoids loss of flux closure at the pinned cell
        # when subtracting the high-density hydrostatic pressure gradient.
        rhs = -h*(np.diff(u,axis=1)+np.diff(v,axis=0))
        p = np.zeros(nx*ny)
        p[1:] = solve(rhs.ravel()[1:])
        p = p.reshape(ny,nx)
        u[:,1:-1] -= bu*np.diff(p,axis=1)/h
        v[1:-1] -= bv*np.diff(p,axis=0)/h
    return u,v


def measure(case, grids):
    ratio = {1:.1,2:.001}[case]
    _,coef = interior_solution(2,ratio,16,32)
    results = []
    for n in grids:
        solver = make_hysing_solver(case,n,"plic",surface_tension=False,exact_disc=True,
                                    material_momentum=True,conservative_stress=True,harmonic_vertex=True,
                                    pressure_preconditioner="amg")
        a=solver.alpha.numpy()
        links=dict(arithmetic=((a[:,:-1]+a[:,1:])/2,(a[:-1]+a[1:])/2),
                   plic=plic_links(solver.alpha),circle=circle_links(n))
        dt=1e-5
        solver.step(dt)
        modes={}
        for label,pair in links.items():
            faces=projection(pair,solver.tp.rho_liquid,solver.tp.rho_gas,solver.dx,.98)
            div=(np.diff(faces[0],axis=1)+np.diff(faces[1],axis=0))/solver.dx
            result=dict(max_divergence_s2=float(np.abs(div).max()), regions={})
            if label=='arithmetic':
                mismatch=max(np.max(np.abs(f-v.numpy()/dt)) for f,v in zip(faces,(solver.u,solver.v)))
                result['production_max_discrepancy_m_s2']=float(mismatch)
            for region,lo,hi in [('core',0.,.75),('rim',.75,1.)]:
                x,y,w=disk_nodes(lo,hi,48,512)
                difference=sample_faces(faces,x,y,n)-interior_acceleration(x,y,coef,.98)
                result['regions'][region]=dict(rms_m_s2=vector_rms(difference,w),
                                               vertical_bias_m_s2=float(np.sum(w*difference[...,1])))
            modes[label]=result
        results.append(dict(cpd=n, methods=modes))
    return dict(case=case, grids=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpd',type=int,nargs='+',default=[8,16,32,64])
    p.add_argument('--check-against',type=Path)
    opts=p.parse_args()
    if min(opts.cpd)<4:
        p.error('require at least four cells per diameter')
    rows=[measure(c,opts.cpd) for c in (1,2)]
    if opts.check_against:
        from check_hysing_centroid_feedback import compare
        compare(rows,json.loads(opts.check_against.read_text()))
    print(json.dumps(rows,indent=2,allow_nan=False))
