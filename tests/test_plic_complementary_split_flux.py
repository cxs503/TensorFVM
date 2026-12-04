import pytest
import torch

from scripts.verify_plic_stationary_phase_partition import circulation, trial
from tensorfvm.vof_plic import advect_plic


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_pure_reservoirs_remain_exact(order):
    row=trial(16,"elvira",True,order,5)
    assert row["changed_cells"]==0
    assert row["max_cell_balance_error"]<1.e-14


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_complementary_update_on_mixed_cells(order):
    n=16
    u,v=circulation(n)
    a=torch.linspace(.01,.99,n*n,dtype=u.dtype).reshape(n,n)
    mask=torch.ones_like(a,dtype=torch.bool)
    mask[:2]=False
    settings=dict(order=order,conservative_bounds=True,split_compression=mask)
    x=advect_plic(a,u,v,.01,1/n,1/n,**settings)
    y=advect_plic(a,u,v,.01,1/n,1/n,**settings,complementary_split_flux=True)
    torch.testing.assert_close(x,y,atol=2e-15,rtol=0)


@pytest.mark.parametrize("flag,count", [
    ("half_face_velocities",2), ("linear_face_flux",2), ("subface_velocities",3), ("quadratic_face_flux",3),
])
def test_resolved_face_profiles_preserve_closed_reservoirs(flag,count):
    n=16
    u,v=circulation(n)
    a=u.new_zeros(n,n)
    a[n//2:]=1.
    u=u[...,None].expand(-1,-1,count)
    v=v[...,None].expand(-1,-1,count)
    result=advect_plic(a,u,v,.05,1/n,1/n,split_compression=True,conservative_bounds=True,
                       complementary_split_flux=True,**{flag:True})
    assert torch.equal(result,a)


def test_rt0_factory_accepts_complementary_flux():
    from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver
    solver=make_hysing_rt0_solver(2,8,formulation="rt0_capillary",complementary_split_flux=True)
    assert solver.tp.plic_complementary_split_flux
    solver.step(.0001)
    assert torch.isfinite(solver.alpha).all()


def test_direct_phase_flux_integrates_oblique_gas_corner():
    from tensorfvm.vof_plic import _direct_phase_fluxes

    depth = 2.**-12
    normal = torch.tensor([1.,1.],dtype=torch.float64)
    c = torch.tensor(2.-depth,dtype=torch.float64)
    for width in (.2, depth, depth/2):
        courant = c.new_tensor([width,-width])
        liquid, gas = _direct_phase_fluxes(normal,c,normal,c,courant)
        corner = (depth**2 - max(depth-width,0.)**2)/2
        torch.testing.assert_close(gas,c.new_tensor([corner,0.]),rtol=1e-12,atol=0.)
        torch.testing.assert_close(liquid+gas,courant,rtol=2e-15,atol=0.)


def test_direct_phase_flux_supports_the_rt0_factory():
    from tensorfvm.twophase_gap.hysing_rt0 import make_hysing_rt0_solver

    solver = make_hysing_rt0_solver(2,8,formulation="rt0_capillary",direct_phase_flux=True)
    assert solver.tp.plic_direct_phase_flux
    solver.step(.0001)
    assert torch.isfinite(solver.alpha).all()
