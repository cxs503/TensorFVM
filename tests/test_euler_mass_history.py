import pytest
import torch

from tensorfvm.high_order_reconstruction import EulerSolver, make_rectangular_mesh


@pytest.mark.parametrize("nx,ny,lx,ly", [(2,3,1.,2.), (3,2,2.,3.), (4,4,1.,1.)])
@pytest.mark.parametrize("method", ["rk2", "rk3"])
def test_uniform_mass_history(nx, ny, lx, ly, method):
    mesh = make_rectangular_mesh(nx, ny, lx, ly)
    q = torch.zeros((mesh.ncell, 4), dtype=torch.float64)
    q[:, 0] = 1.2
    q[:, 3] = 2.5
    solver = EulerSolver(mesh, limiter="none", flux_scheme="ausm_plus", time_method=method)
    result = solver.run(q, 3, cfl=0.05, report_interval=1)
    torch.testing.assert_close(result["q"], q, atol=1e-10, rtol=1e-10)
    for row in result["history"]:
        assert row["mass"] == pytest.approx(1.2*lx*ly, abs=1e-10)
    assert len(result["history"]) == 3
