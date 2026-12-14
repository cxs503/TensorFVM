"""Exact native solver on independently assembled Cartesian fluid cells.

Does not exercise the OpenFOAM file parser, SST implementation or GPU.
"""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tensorfvm.native_vof3d import Boundary, FluidPair, PolyhedralVOF


class CartesianMesh(SimpleNamespace):
    def patch_faces(self, name):
        for pg in self.patches:
            if pg["name"] == name:
                return np.arange(pg["startFace"], pg["startFace"] + pg["nFaces"])
        raise KeyError(name)


def cartesian_mesh(shape, origin, size, removed=lambda ijk:False, classify=None):
    h=np.asarray(size,float)/shape
    origin=np.asarray(origin,float)
    all_indices=list(itertools.product(*[range(n) for n in shape]))
    ids={ijk:i for i,ijk in enumerate(q for q in all_indices if not removed(q))}
    centers=np.array([origin+(np.asarray(ijk)+.5)*h for ijk in ids])
    internal=[];boundary={}
    for ijk,i in ids.items():
        for axis in range(3):
            for sign in (-1,1):
                neighbor=list(ijk);neighbor[axis]+=sign;neighbor=tuple(neighbor)
                cf=centers[i].copy();cf[axis]+=sign*h[axis]/2
                sf=np.zeros(3);sf[axis]=sign*np.prod(h)/h[axis]
                if neighbor in ids:
                    j=ids[neighbor]
                    if j>i:internal.append((i,j,cf,sf))
                else:
                    inside=all(0<=neighbor[k]<shape[k] for k in range(3))
                    patch='hull' if inside else classify(ijk,axis,sign)
                    boundary.setdefault(patch,[]).append((i,-1,cf,sf))
    faces=internal.copy();patches=[]
    for name,group in sorted(boundary.items()):
        patches.append(dict(name=name,startFace=len(faces),nFaces=len(group)))
        faces+=group
    owner=np.array([p[0] for p in faces]);neighbor=np.array([p[1] for p in internal],int)
    return CartesianMesh(owner=owner,neighbour=neighbor,cell_centers=centers,cell_volumes=np.full(len(ids),np.prod(h)),face_centers=np.array([p[2] for p in faces]),face_area_vectors=np.array([p[3] for p in faces]),patches=patches,n_faces=len(faces),n_cells=len(ids),n_internal_faces=len(internal))


def run_cube(resolution,steps=6):
    shape=(3*resolution,3*resolution,3*resolution)
    # Solid unit cube x,y=[-0.5,0.5], z=[-1.5,-0.5] immersed below a flat surface.
    def removed(ijk):
        i,j,k=ijk
        return resolution<=i<2*resolution and resolution<=j<2*resolution and resolution//2<=k<3*resolution//2
    m=cartesian_mesh(shape,(-1.5,-1.5,-2),(3,3,3),removed,lambda ijk,axis,sign:'air' if axis==2 and sign==1 else 'outer')
    bc={'air':Boundary('atmosphere'),'outer':Boundary('slip'),'hull':Boundary('wall')}
    solver=PolyhedralVOF(m,bc,force_patches=['hull'])
    unobserved=PolyhedralVOF(m,bc)
    init=solver.alpha.copy(); histories=[]
    for _ in range(steps):
        d=solver.step(.01);d0=unobserved.step(.01)
        assert 'wall_forces' not in d0
        np.testing.assert_array_equal(solver.U,unobserved.U)
        np.testing.assert_array_equal(solver.p,unobserved.p)
        np.testing.assert_array_equal(solver.alpha,unobserved.alpha)
        f=d['wall_forces']['hull']; histories.append(dict(time_s=d['time'],**f))
        np.testing.assert_allclose(f['total_force_N'],[0,0,1025*9.81],atol=1e-7)
        assert f['patch_closure_fraction']<1e-14
        assert abs(d['water_budget'])<1e-10
    np.testing.assert_allclose(solver.U,0,atol=1e-10)
    np.testing.assert_allclose(solver.alpha,init,atol=1e-12)
    return dict(cells=m.n_cells,hull_faces=len(m.patch_faces('hull')),resolution=resolution,histories=histories,max_velocity_ms=float(np.max(np.abs(solver.U))),water_budget_m3=float(d['water_budget']),expected_buoyancy_N=1025*9.81)


def run_couette(nz,steps=12):
    H=.2;U=-1.4;A=1.7;mu=.03;rho=1000.
    shape=(4,3,nz)
    def classify(ijk,axis,sign):
        if axis==0:return ('inlet' if sign==1 else 'outlet')+str(ijk[2])
        if axis==1:return 'air' if sign==1 else 'side'
        return 'top' if sign==1 else 'hull'
    m=cartesian_mesh(shape,(0,0,0),(A,1,H),classify=classify)
    bc={'air':Boundary('atmosphere'),'side':Boundary('slip'),'top':Boundary('wall',(U,0,0)),'hull':Boundary('wall')}
    for k in range(nz):
        u=U*(k+.5)/nz
        bc['inlet'+str(k)]=Boundary('inlet',(u,0,0),1.)
        bc['outlet'+str(k)]=Boundary('flowOutlet',(u,0,0),1.)
    vel=np.zeros((m.n_cells,3));vel[:,0]=U*m.cell_centers[:,2]/H
    fluid=FluidPair(rho_water=rho,nu_water=mu/rho,rho_air=rho,nu_air=mu/rho,gravity=0.)
    s=PolyhedralVOF(m,bc,initial_velocity=vel,alpha=np.ones(m.n_cells),fluids=fluid,force_patches=['hull','top'])
    histories=[]
    for _ in range(steps):
        d=s.step(min(.01,s.stable_dt(.4)))
        f=d['wall_forces'];histories.append(dict(time_s=d['time'],bottom=f['hull'],top=f['top']))
        np.testing.assert_allclose(f['hull']['viscous_force_N'],[mu*A*U/H,0,0],atol=1e-8)
        np.testing.assert_allclose(f['top']['viscous_force_N'],[-mu*A*U/H,0,0],atol=1e-8)
        np.testing.assert_allclose(np.add(f['hull']['viscous_force_N'],f['top']['viscous_force_N']),0,atol=1e-8)
        assert abs(d['water_budget'])<1e-9
    np.testing.assert_allclose(s.U,vel,atol=1e-10)
    return dict(cells=m.n_cells,nz=nz,histories=histories,expected_drag_N=-mu*A*U/H,max_velocity_error_ms=float(np.max(np.abs(s.U-vel))),water_budget_m3=float(d['water_budget']))


@pytest.mark.parametrize('resolution',[2,4,8])
def test_native_submerged_cube(resolution):
    run_cube(resolution)


@pytest.mark.parametrize('nz',[4,16,64])
def test_native_couette(nz):
    run_couette(nz)


if __name__=='__main__':
    results={'cube':[run_cube(n) for n in (2,4,8)],'couette':[run_couette(n) for n in (4,16,64)]}
    Path('native_force_cpu_evidence.json').write_text(json.dumps(results,indent=2)+'\n')
    for k,rows in results.items():
        for r in rows:
            last=r['histories'][-1]
            print(k,r['cells'],last.get('total_force_N',last.get('bottom',{}).get('viscous_force_N')),r.get('max_velocity_ms',r.get('max_velocity_error_ms')),r['water_budget_m3'])
