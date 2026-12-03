import pytest
import torch

from tensorfvm.two_phase_solver import TwoPhaseConfig
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def test_sealed_face_flux_rejects_open_tank():
    with pytest.raises(ValueError, match='sealed pressure gauge'):
        TwoPhaseConfig(pressure_face_flux_matvec=True)


@pytest.mark.parametrize("parallel", [False, True])
def test_projection_removes_given_gradient_and_preserves_constant(parallel):
    solver = make_hysing_solver(2, 8, 'plic', exact_disc=True, pressure_link_width=1.,
                                pressure_parallel_paths=parallel, pressure_face_flux_matvec=True)
    torch.manual_seed(274)
    q = torch.randn_like(solver.p)
    ru, rv = solver._projection_inverse_density()
    constant = torch.full_like(q, 2.**48)
    assert torch.count_nonzero(solver._sealed_pressure_flux_sum(constant, ru, rv)) == 0
    u, v = torch.zeros_like(solver.u), torch.zeros_like(solver.v)
    dt = .001
    u[:, 1:-1] = dt * ru * q.diff(dim=1) / solver.dx
    v[1:-1] = dt * rv * q.diff(dim=0) / solver.dy
    dp = solver._projection_pressure(u, v, dt)
    assert solver.cg_diagnostics['converged']
    torch.testing.assert_close(dp-dp.mean(), q-q.mean(), atol=1e-7, rtol=0.)
    a, b = solver._velocity_correction(u,v,dp,dt)
    assert max(a.abs().max(), b.abs().max()) < 1e-9
