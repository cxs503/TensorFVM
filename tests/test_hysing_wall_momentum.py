"""Manufactured controls for tangential momentum on the Hysing rectangle."""
import math

import pytest
import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def sealed_solver(n, **kwargs):
    config = TwoPhaseConfig(enabled=True, sealed_pressure_gauge=True, hysing_walls=True,
                            top_atmosphere=False, rho_liquid=1., rho_gas=1.,
                            mu_liquid=1., mu_gas=1., **kwargs)
    return TwoPhaseSolver(GridConfig(nx=n, ny=2*n, length=1., height=2.), config)


@pytest.mark.parametrize("n", [8, 16, 32])
def test_wall_diffusion_modes(n, monkeypatch):
    s = sealed_solver(n)
    y = (torch.arange(s.ny, dtype=s.u.dtype) + 0.5) * s.dy
    x = (torch.arange(s.nx, dtype=s.u.dtype) + 0.5) * s.dx
    # Sine vanishes at the lids; cosine has zero derivative on the sides.
    s.u[:, 1:-1] = torch.sin(math.pi * y[:, None] / 2.)
    s.v[1:-1, :] = torch.cos(math.pi * x[None, :])
    old_u, old_v = s.u.clone(), s.v.clone()
    dt = 0.1 * s.dx**2
    projection = s._projection_pressure

    def inspect_predictor(u, v, dt):
        for field, old, sample, wave, h in [
                (u, old_u, ([0, -1], n//2), math.pi / 2., s.dy),
                (v, old_v, (n, [0, -1]), math.pi, s.dx)]:
            measured = (field[sample] - old[sample]) / dt
            eigenvalue = -4. * math.sin(0.5 * wave * h)**2 / h**2
            torch.testing.assert_close(measured, eigenvalue * old[sample], atol=2e-12, rtol=0.)
            # Standard second-order consistency bound for the sine symbol.
            error = (measured + wave**2 * old[sample]).abs().max().item()
            assert error <= h**2 * wave**4 / 12. + 2e-12
        return projection(u, v, dt)

    monkeypatch.setattr(s, "_projection_pressure", inspect_predictor)
    s.step(dt)


@pytest.mark.parametrize("scheme", ["upwind", "limited2"])
def test_hydrostatic_column_balances_at_side_faces(scheme):
    s = sealed_solver(12, gravity=0.98, momentum_advection=True, momentum_advection_scheme=scheme)
    y = (torch.arange(s.ny, dtype=s.v.dtype) + 0.5) * s.dy
    s.p[:] = -s.tp.gravity * y[:, None]
    s.step(s.stable_time_step())
    assert max(s.u.abs().max(), s.v.abs().max()).item() < 1e-13


def test_mixed_wall_requires_closed_box():
    with pytest.raises(ValueError, match="sealed_pressure_gauge"):
        TwoPhaseConfig(enabled=True, hysing_walls=True)


@pytest.mark.parametrize("scheme", ["upwind", "limited2"])
def test_side_column_predicts_vertical_acceleration(scheme, monkeypatch):
    s = sealed_solver(12, gravity=0.98, momentum_advection=True, momentum_advection_scheme=scheme)
    # An affine patch has zero Laplacian. At an interior height its exact
    # advective acceleration is v*dv/dy in both wall-adjacent columns.
    y = torch.arange(s.ny + 1, dtype=s.v.dtype) * s.dy
    s.v[1:-1] = y[1:-1, None]
    row = s.ny // 2
    dt = s.stable_time_step()
    projection = s._projection_pressure

    def inspect_predictor(u, v, dt):
        acceleration = (v[row, [0, -1]] - y[row]) / dt
        expected = (-y[row] - s.tp.gravity).expand_as(acceleration)
        torch.testing.assert_close(acceleration, expected, atol=1e-12, rtol=0.)
        return projection(u, v, dt)

    monkeypatch.setattr(s, "_projection_pressure", inspect_predictor)
    s.step(dt)
