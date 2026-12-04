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
