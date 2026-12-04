import pytest
import torch

from tensorfvm.twophase_gap.wall_pressure import tank_pressure_load


@pytest.mark.parametrize("nx,ny", [(2,2),(13,7),(6,17)])
@pytest.mark.parametrize("gauge", [0., 1024.])
def test_bilinear_pressure_force_and_centre_moment(nx, ny, gauge):
    width, height = 1., 2.
    dx, dy = width/nx, height/ny
    x = (torch.arange(nx,dtype=torch.float64)+.5)*dx-width/2
    y = (torch.arange(ny,dtype=torch.float64)[:,None]+.5)*dy-height/2
    # These samples equal exact cell means of the bilinear polynomial.
    p = gauge+2*x-3*y+5*x*y
    load = tank_pressure_load(p,dx,dy)
    area = width*height
    assert load["force_x_N_per_m"] == pytest.approx(2*area,abs=1e-11)
    assert load["force_y_N_per_m"] == pytest.approx(-3*area,abs=1e-11)
    assert load["moment_about_centre_N"] == pytest.approx(5*area*(width**2-height**2)/12,abs=1e-11)


def test_hydrostatic_tank_load_and_constant_gauge():
    p = torch.arange(4,dtype=torch.float64)[:,None].expand(4,2)*(-980*.5)
    assert tank_pressure_load(p,.5,.5) == dict(force_x_N_per_m=0.,force_y_N_per_m=-1960.,moment_about_centre_N=0.)
    assert all(v==0 for v in tank_pressure_load(torch.ones_like(p),.5,.5).values())


@pytest.mark.parametrize("half", [False, True])
def test_wall_loads_follow_physical_observations_on_full_and_reflected_tank(half):
    from types import SimpleNamespace

    from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, compare_hysing_trajectory

    scales = HysingUnitScales(.5, 2., 4.)
    nx = 4 if half else 8
    dx = .125
    dy = .25
    x = (torch.arange(nx, dtype=torch.float64) + .5)*dx - .5
    y = (torch.arange(8, dtype=torch.float64)[:, None] + .5)*dy - 1.
    pressure_shape = -3*y + (0 if half else 2*x + 5*x*y)
    solver = SimpleNamespace(time=0., dx=dx/scales.length_m, dy=dy/scales.length_m,
                             alpha=torch.full((8,nx), .5, dtype=torch.float64),
                             v=torch.zeros(9,nx, dtype=torch.float64),
                             p=torch.zeros(8,nx, dtype=torch.float64),
                             hysing_unit_scales=scales, hysing_symmetry_half_domain=half)
    def advance(dt):
        solver.time += dt
        physical_time = solver.time*scales.length_m/scales.velocity_m_s
        solver.p.copy_((1024. + physical_time*pressure_shape) / 16.)

    solver.step = advance
    solver.stable_time_step = lambda: .4
    times = [0., .025, .075, .2]
    curves = {"manufactured": {"rise_velocity_m_s": [(t,0.) for t in times]}}
    rows = compare_hysing_trajectory(solver, curves, .2, wall_pressure_loads=True)
    assert len(rows) == len(times)
    for row,t in zip(rows,times,strict=True):
        load = row["wall_pressure_load"]
        assert load["force_y_N_per_m"] == pytest.approx(-6*t, abs=1e-11)
        assert load["force_x_N_per_m"] == pytest.approx(0. if half else 4*t, abs=1e-11)
        assert load["moment_about_centre_N"] == pytest.approx(0. if half else -2.5*t, abs=1e-11)


def test_two_layer_hydrostatic_weight_and_uniform_acceleration():
    from tensorfvm.twophase_gap.wall_pressure import tank_vertical_momentum

    alpha = torch.tensor([[1.,1.],[1.,1.],[0.,0.],[0.,0.]],dtype=torch.float64)
    rho = 2.+6.*alpha
    # Integrate top-down with g=3, cell depth 0.5 m, width 2 m.
    p = 1.5*(rho.flip((0,)).cumsum(0).flip((0,))-.5*rho)
    load = tank_pressure_load(p,1.,.5)
    v = torch.full((5,2),.75,dtype=torch.float64)
    state = tank_vertical_momentum(alpha,v,1.,.5,8.,2.)
    assert state["mass_kg_per_m"] == 20.
    assert state["momentum_y_N_s_per_m"] == 15.
    assert load["force_y_N_per_m"] == -3*state["mass_kg_per_m"]
    # A face speed increasing linearly from 0 to 2 m/s gives cell means
    # 0.25, 0.75, 1.25, 1.75 over four equal-area strips.
    linear = torch.arange(5,dtype=torch.float64)[:,None].expand(5,2)*.5
    assert tank_vertical_momentum(alpha,linear,1.,.5,8.,2.)["momentum_y_N_s_per_m"] == 14.
    with pytest.raises(ValueError,match="velocities"):
        tank_vertical_momentum(alpha,v[:-1],1.,.5,8.,2.)


def test_interior_vertical_forces_cancel_for_stratified_hydrostatic_columns():
    from scripts.verify_hysing_vertical_impulse import interior_vertical_forces

    rho=torch.tensor([[8.,9.],[4.,3.],[2.,1.]],dtype=torch.float64)
    dy,dx,g=.25,.5,3.
    p=g*dy*(rho.flip((0,)).cumsum(0).flip((0,))-.5*rho)+1024.
    pressure,weight=interior_vertical_forces(p,rho,dx,dy,g)
    expected_mass=dx*dy*(4.+3.+(8.+9.+2.+1.)/2)
    assert weight==-g*expected_mass
    assert pressure==-weight


@pytest.mark.parametrize("nx,ny,gauge", [(2,2,0.),(9,13,42.),(7,4,-2048.)])
def test_each_wall_recovers_signed_bilinear_load_and_moment(nx,ny,gauge):
    width,height=1.,2.
    dx,dy=width/nx,height/ny
    x=(torch.arange(nx,dtype=torch.float64)+.5)*dx-width/2
    y=(torch.arange(ny,dtype=torch.float64)[:,None]+.5)*dy-height/2
    a,b,k=2.,-3.,5.
    p=gauge+a*x+b*y+k*x*y
    load=tank_pressure_load(p,dx,dy,resolve_walls=True)
    walls=load.pop("walls_relative_to_mean_pressure")
    for side,sign in (("right",1),("left",-1)):
        assert walls[side]["force_x_N_per_m"]==pytest.approx(a*width*height/2)
        assert walls[side]["moment_about_centre_N"]==pytest.approx(-sign*(b+sign*k*width/2)*height**3/12)
    for side,sign in (("top",1),("bottom",-1)):
        assert walls[side]["force_y_N_per_m"]==pytest.approx(b*width*height/2)
        assert walls[side]["moment_about_centre_N"]==pytest.approx(sign*(a+sign*k*height/2)*width**3/12)
    for key,v in load.items():
        assert sum(w[key] for w in walls.values())==pytest.approx(v)
