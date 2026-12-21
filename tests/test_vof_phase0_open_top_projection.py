"""Manufactured discrete pressure on the Phase0 open-top MAC grid."""
import pytest
import torch

from tensorfvm.vof_phase0.solver import Phase0TwoPhaseSolver


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("layout", ["liquid", "gas", "stratified", "mixed_top"])
def test_open_top_manufactured_projection(n, layout):
    solver = Phase0TwoPhaseSolver(
        n, n, 1.0, 1.0, rho_liquid=1000.0, rho_gas=1.0,
        surface_model="two_phase", cg_rtol=1e-12, cg_max_iter=5000,
    )
    x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    y = x[:, None]
    alpha = torch.zeros((n, n), dtype=torch.float64)
    if layout == "liquid":
        alpha.fill_(1.0)
    elif layout == "stratified":
        alpha[:n // 2, :] = 1.0
    elif layout == "mixed_top":
        alpha[:, :n // 2] = 1.0
    solver.set_alpha(alpha)
    rho = 1.0 + 999.0 * alpha
    dt = 0.01
    h = 1.0 / n
    # Independent manufactured face fluxes; do not call solver._face_inv_rho.
    q = (1 - y * y) * (1 + 0.2 * torch.cos(2 * torch.pi * x))[None, :]
    solver.u[:, 1:-1] = (
        dt * 2 / (rho[:, 1:] + rho[:, :-1]) * (q[:, 1:] - q[:, :-1]) / h
    )
    solver.v[1:-1, :] = (
        dt * 2 / (rho[1:, :] + rho[:-1, :]) * (q[1:, :] - q[:-1, :]) / h
    )
    solver.v[-1, :] = -dt / rho[-1, :] * q[-1, :] / (0.5 * h)
    solver.project(dt)
    div = ((solver.u[:, 1:] - solver.u[:, :-1]) / h
           + (solver.v[1:, :] - solver.v[:-1, :]) / h)
    assert solver.cg_last["converged"]
    assert div.abs().max().item() < 1e-9
    assert max(solver.u.abs().max().item(), solver.v.abs().max().item()) < 1e-10
    assert (solver.p - q).abs().max().item() < 1e-8
