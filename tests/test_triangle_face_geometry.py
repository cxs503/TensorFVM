import pytest
import torch
from tensorfvm.high_order_reconstruction import make_rectangular_mesh

@pytest.mark.parametrize("nx,ny,lx,ly", [(1,1,1.,1.),(2,2,1.,1.),(2,3,2.,1.),(3,2,1.,2.),(4,7,3.,.5),(7,4,.5,3.)])
def test_face_geometry(nx,ny,lx,ly):
    m=make_rectangular_mesh(nx,ny,lx,ly)
    S=m.face_area_vectors; x=m.face_centers; v=m.cell_volumes
    o=m.owner; i=m.interior; n=m.neighbor[i]
    assert bool((v>0).all() and torch.isfinite(S).all())
    assert m.ncell == 2*nx*ny
    assert int(m.boundary.sum()) == 2*(nx+ny)
    assert abs(float(v.sum())-lx*ly)<1e-10
    assert float((v-lx*ly/(2*nx*ny)).abs().max())<1e-10
    b=x[m.boundary]
    d=torch.stack([b[:,0].abs(),(b[:,0]-lx).abs(),b[:,1].abs(),(b[:,1]-ly).abs()]).min(0).values
    assert float(d.max())<1e-10
    assert bool(((S*(x-m.cell_centers[o])).sum(1)>0).all())
    closure=torch.zeros_like(m.cell_centers)
    closure.index_add_(0,o,S)
    closure.index_add_(0,n,-S[i])
    assert float(closure.abs().max())<1e-10
    flux=(x*S).sum(1)
    div=torch.zeros_like(v)
    div.index_add_(0,o,flux)
    div.index_add_(0,n,-flux[i])
    assert float((div/v-2).abs().max())<1e-10
