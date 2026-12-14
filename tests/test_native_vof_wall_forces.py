"""Independent algebra/finite-volume checks of wall traction conventions."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import solve

from tensorfvm.native_vof_wall_forces import select_force_faces, summarize_wall_traction, wall_traction


def submerged_box():
    # Owner-outward fluid normals point INTO this 2 x 3 x 4 m solid.
    sf = np.array([[12,0,0],[-12,0,0],[0,8,0],[0,-8,0],[0,0,6],[0,0,-6.]], float)
    z = np.array([-5., -5., -5., -5., -7., -3.])
    return sf, z


def test_closed_box_hydrostatic_force_and_gauge_invariance():
    sf,z = submerged_box()
    rho = np.full(6,1025.)
    gh = -9.80665*z
    zeros = np.zeros((6,3))
    for gauge in (0.,1e5,-1200.):
        d = summarize_wall_traction(np,sf,gh,rho,np.full(6,gauge),np.zeros(6),zeros,zeros)
        np.testing.assert_allclose(d["total_force_N"],[0,0,1025*9.80665*24],atol=1e-8)
        assert abs(d["total_drag_N"]) < 1e-8
        assert d["patch_closure_fraction"] == 0


def test_pressure_front_back_sign_and_sst_no_double_counting():
    sf = np.array([[-2.,0,0],[2.,0,0]])
    rho=np.full(2,1000.)
    k=np.array([.3,.15])
    physical=np.array([1300.,900.])
    modified=physical+2/3*rho*k
    zeros=np.zeros((2,3))
    d=summarize_wall_traction(np,sf,np.zeros(2),rho,modified,np.zeros(2),zeros,zeros,k)
    np.testing.assert_allclose(d["mechanical_pressure_force_N"],[-800,0,0],atol=1e-12)
    np.testing.assert_allclose(d["turbulent_normal_force_N"],[-200,0,0],atol=1e-12)
    assert d["pressure_drag_N"] == pytest.approx(1000.)
    np.testing.assert_allclose(np.add(d["mechanical_pressure_force_N"],d["turbulent_normal_force_N"]),d["pressure_force_N"])


@pytest.mark.parametrize("cells",[4,16,64])
def test_independent_fv_couette_wall_diffusion(cells):
    # Real cell-centred FV solve of steady Couette flow: mu=0.03 Pa s,
    # gap H=0.2 m, top wall U=-1.4 m/s, stationary bottom, area=1.7 m2.
    mu,H,U,A=.03,.2,-1.4,1.7
    h=H/cells
    interior=mu*A/h
    wall=mu*A/(h/2)
    M=np.zeros((cells,cells));rhs=np.zeros(cells)
    for j in range(cells-1):
        M[j,j]+=interior;M[j+1,j+1]+=interior
        M[j,j+1]-=interior;M[j+1,j]-=interior
    M[0,0]+=wall;M[-1,-1]+=wall;rhs[-1]+=wall*U
    values=solve(M,rhs)
    np.testing.assert_allclose(values,U*(np.arange(cells)+.5)/cells,rtol=1e-12,atol=1e-12)
    sf=np.array([[0.,-A,0],[0,A,0]])
    wall_vel=np.array([[0.,0,0],[U,0,0]])
    predicted=np.array([[values[0],0,0],[values[-1],0,0]])
    vectors=wall_traction(np,sf,np.zeros(2),np.ones(2),np.zeros(2),np.full(2,wall),predicted,wall_vel)
    expected=mu*A*U/H
    np.testing.assert_allclose(vectors["viscous"][:,0],[expected,-expected],atol=1e-12)
    np.testing.assert_allclose(vectors["viscous_normal"],0,atol=1e-12)
    d=summarize_wall_traction(np,sf[:1],np.zeros(1),np.ones(1),np.zeros(1),np.full(1,wall),predicted[:1],wall_vel[:1])
    assert d["viscous_drag_N"] == pytest.approx(-expected)
    np.testing.assert_allclose(M@values,rhs,atol=1e-11)


def test_full_discrete_normal_term_not_silently_discarded():
    sf=np.array([[0.,2,0]])
    d=summarize_wall_traction(np,sf,np.zeros(1),np.ones(1),np.zeros(1),np.array([3.]),np.array([[-2.,.1,0]]),np.zeros((1,3)))
    np.testing.assert_allclose(d["viscous_force_N"],[-6.,.3,0])
    np.testing.assert_allclose(d["viscous_normal_force_N"],[0,.3,0])
    np.testing.assert_allclose(d["viscous_tangential_force_N"],[-6.,0,0])


def test_rejects_nonfinite_and_invalid_geometry():
    sf=np.array([[1.,0,0]])
    z=np.zeros(1);v=np.zeros((1,3));one=np.ones(1)
    for bad in (np.array([[-1.]]),np.array([np.nan]),-one):
        with pytest.raises(ValueError):
            wall_traction(np,sf,z,one,z,bad,v,v)
    with pytest.raises(ValueError):
        wall_traction(np,v,z,one,z,one,v,v)
    with pytest.raises(ValueError):
        wall_traction(np,sf,z,one,z,one,v,v,k=-one)


def test_select_force_faces_is_opt_in_and_rejects_other_boundaries():
    mesh=SimpleNamespace(n_internal_faces=2,n_faces=6,patch_faces=lambda n:np.array([2,3]))
    bc={"hull":SimpleNamespace(kind="wall"),"inlet":SimpleNamespace(kind="inlet")}
    assert select_force_faces(mesh,bc,[]) == {}
    np.testing.assert_array_equal(select_force_faces(mesh,bc,["hull"])["hull"],[2,3])
    for bad in ("hull",["inlet"],["hull","hull"],["unknown"]):
        with pytest.raises(ValueError):
            select_force_faces(mesh,bc,bad)
