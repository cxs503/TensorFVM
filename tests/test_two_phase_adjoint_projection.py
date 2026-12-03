import pytest
import torch

from tensorfvm.two_phase_solver import GridConfig, TwoPhaseConfig, TwoPhaseSolver


def box(width=None):
    mesh = GridConfig(nx=9, ny=13, length=1., height=2.)
    config = TwoPhaseConfig(enabled=True, top_atmosphere=False, sealed_pressure_gauge=True,
                            warm_start_pressure=True, rho_liquid=1000., rho_gas=1.,
                            vof_scheme="plic", pressure_link_width=width)
    solver = TwoPhaseSolver(mesh, config)
    if width is None:
        solver.set_alpha((torch.arange(9)[None, :]+torch.arange(13)[:, None] > 8).double())
    else:
        solver.set_alpha((torch.arange(9)[None, :] + .7*torch.arange(13)[:, None] - 6.).double().clamp(0., 1.))
    return solver


@pytest.mark.parametrize("width", [None, 0., .5, 1.])
def test_transpose_reciprocity_for_a_density_jump_on_rectangular_cells(width):
    s = box(width)
    if width is not None:
        # The reciprocity check compares two independently terminated PCG solves.
        s.tp.pressure_rtol = 1.e-12
    rng = torch.Generator().manual_seed(391)
    u, v, wu, wv = [torch.randn(f.shape, generator=rng, dtype=f.dtype) for f in (s.u, s.v, s.u, s.v)]
    u[:, [0, -1]], v[[0, -1]] = 0., 0.
    dt = .01
    dp = s._projection_pressure(u, v, dt)
    pu, pv = s._velocity_correction(u, v, dp, dt)
    diagnostics, warm = s.cg_diagnostics, s._last_dp
    au, av = s.projected_velocity_weights(wu, wv)
    assert s.cg_diagnostics is diagnostics and s._last_dp is warm
    assert torch.count_nonzero(au[:, [0, -1]]) == torch.count_nonzero(av[[0, -1]]) == 0
    expected = (wu*pu).sum() + (wv*pv).sum()
    torch.testing.assert_close((au*u).sum()+(av*v).sum(), expected, atol=2.e-8, rtol=0.)
    tiny_u, tiny_v = s.projected_velocity_weights(1.e-20*wu, 1.e-20*wv)
    torch.testing.assert_close(tiny_u/1.e-20, au, atol=1.e-9, rtol=1.e-9)
    torch.testing.assert_close(tiny_v/1.e-20, av, atol=1.e-9, rtol=1.e-9)


def test_boundary_only_observable_and_invalid_weights():
    s = box()
    u, v = torch.zeros_like(s.u), torch.zeros_like(s.v)
    u[:, 0], v[-1] = 2., 3.
    au, av = s.projected_velocity_weights(u, v)
    assert torch.count_nonzero(au) == torch.count_nonzero(av) == 0
    with pytest.raises(ValueError, match="shapes"):
        s.projected_velocity_weights(u[:, :-1], v)
    u[0, 2] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        s.projected_velocity_weights(u, v)
    s.tp.sealed_pressure_gauge = False
    with pytest.raises(ValueError, match="sealed"):
        s.projected_velocity_weights(u, v)


def test_projected_buoyancy_recovers_two_fluid_impulse_at_release():
    from scripts.hysing_initial_potential import acceleration
    from scripts.verify_hysing_force_balance import decompose
    from scripts.verify_hysing_units import make_hysing_solver

    s = make_hysing_solver(2, 16, "plic", mass_momentum=True, conservative_stress=True,
                           harmonic_vertex=True, record_plic_fluxes=True, exact_disc=True)
    r = decompose(s)
    expected = acceleration(2, .001, .98)["acceleration_m_s2"]
    assert r["projected_m_s2"]["gravity"] == pytest.approx(expected, rel=.01)
    assert r["max_adjoint_difference_m_s2"] < 1.e-7
    assert abs(r["closure_m_s2"]) < 1.e-7
    assert r["projected_m_s2"]["advection"] == r["projected_m_s2"]["viscosity"] == 0.
    assert abs(r["gas_weight_change_m_s2"]) < 1.e-14


def test_stress_transpose_closes_on_arbitrary_faces_including_the_lids():
    from scripts.verify_hysing_force_balance import stress_contributions
    from scripts.verify_hysing_units import make_hysing_solver

    s = make_hysing_solver(2, 8, "plic", conservative_stress=True, harmonic_vertex=True)
    rng = torch.Generator().manual_seed(904)
    u, v, w, z = [torch.randn(f.shape, generator=rng, dtype=f.dtype) for f in
                  (s.u, s.v, s.u[:, 1:-1], s.v[1:-1])]
    u[:, [0,-1]], v[[0,-1]] = 0., 0.
    rho = s.rho_field
    ru, rv = .5*(rho[:, :-1]+rho[:, 1:]), .5*(rho[:-1]+rho[1:])
    split = stress_contributions(s, u, v, w, z, ru, rv)
    fu, fv = s._hysing_stress_forces(u, v)
    assert sum(split.values()) == pytest.approx(float((w*fu/ru).sum()+(z*fv/rv).sum()), rel=1.e-12)
