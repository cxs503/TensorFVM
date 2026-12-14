"""Regression for #1612: do not project away incompatible prescribed flux."""
import pytest
import torch

from tensorfvm.internal_flow.mac import MACConfig, StaggeredMAC


@pytest.mark.parametrize('nx,ny', [(8,8),(17,10)])
@pytest.mark.parametrize('scale', [1e-300, 1.0, 1e300])
@pytest.mark.parametrize('sign', [-1,1])
def test_incompatible(nx,ny,scale,sign):
    with pytest.raises(ValueError, match='zero net inlet flux'):
        MACConfig(nx,ny,2.,1.5,0.01,left='inlet',right='wall',inlet_profile=(sign*scale,)*ny)


@pytest.mark.parametrize('nx,ny', [(8,8),(17,10)])
@pytest.mark.parametrize('scale', [0.0, 1e-300, 1.0, 1e300])
def test_compatible(nx,ny,scale):
    MACConfig(nx,ny,2.,1.5,0.01,left='inlet',right='wall',inlet_profile=(scale,-scale)*(ny//2))


@pytest.mark.parametrize('right', ['outlet','developed','convective'])
def test_open(right):
    MACConfig(8,8,2.,1.5,0.01,left='inlet',right=right,inlet_profile=(1.,)*8)


def test_roundoff():
    MACConfig(8,8,2.,1.5,0.01,left='inlet',right='wall',inlet_profile=(0.1,0.2,-0.3,0.,0.,0.,0.,0.))


def test_closed_box():
    MACConfig(8,8,2.,1.5,0.01)


@pytest.mark.parametrize("nx,ny", [(8, 8), (17, 10)])
@pytest.mark.parametrize("right", ["wall", "outlet", "developed", "convective"])
def test_projection_retains_compatible_flux(nx, ny, right, monkeypatch):
    profile = (1., -1.) * (ny // 2) if right == "wall" else (1.,) * ny
    solver = StaggeredMAC(MACConfig(nx, ny, 2., 1.5, 0.01,
                                  left="inlet", right=right, inlet_profile=profile))
    solve_pressure = solver.solve_pressure
    calls = []

    def checked_solve(rhs):
        # Inspect the original equation, not only the centered RHS.
        assert abs(float(rhs.mean())) <= 1e-10
        p = solve_pressure(rhs)
        lap = torch.zeros_like(p)
        dx = (p[1:, :] - p[:-1, :]) / solver.hx**2
        dy = (p[:, 1:] - p[:, :-1]) / solver.hy**2
        lap[:-1, :] += dx
        lap[1:, :] -= dx
        lap[:, :-1] += dy
        lap[:, 1:] -= dy
        assert float((lap - rhs).abs().max()) <= 1e-8
        assert float((lap - (rhs - rhs.mean())).abs().max()) <= 1e-8
        calls.append(1)
        return p

    monkeypatch.setattr(solver, "solve_pressure", checked_solve)
    for _ in range(5):
        solver.step(0.001)
        flux = float(solver.u[-1, :].sum() - solver.u[0, :].sum()) * solver.hy
        assert abs(flux) <= 1e-12
        assert float(solver.divergence().abs().max()) <= 1e-10
    assert len(calls) == 5
