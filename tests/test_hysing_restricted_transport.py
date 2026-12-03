import pytest
import torch

from scripts.verify_hysing_restricted_transport import coarsen_cells, coarsen_faces, replay
from scripts.verify_hysing_units import make_hysing_solver


def test_face_restriction_preserves_integrated_flux_and_discrete_divergence():
    rng = torch.Generator().manual_seed(128)
    u = torch.randn((10, 15), generator=rng, dtype=torch.float64)
    v = torch.randn((11, 14), generator=rng, dtype=torch.float64)
    dx, dy = .12, .37
    U, V = coarsen_faces(u, v)
    div = (u[:, 1:] - u[:, :-1])/dx + (v[1:] - v[:-1])/dy
    coarse_div = (U[:, 1:] - U[:, :-1])/(2*dx) + (V[1:] - V[:-1])/(2*dy)
    torch.testing.assert_close(coarse_div, coarsen_cells(div), rtol=0., atol=3.e-15)
    torch.testing.assert_close(2*dy*U.sum(dim=0), dy*u[:, ::2].sum(dim=0))
    with pytest.raises(ValueError, match="even"):
        coarsen_cells(u)


@pytest.mark.parametrize("profile", [{}, {"spline_velocity": True}, {"quadratic_velocity": True}])
def test_restricted_transport_retains_a_stationary_planar_interface(profile):
    solver = make_hysing_solver(2, 16, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True)
    solver.tp.gravity = 0.
    # For a plane there is no capillary curvature. A sealed cell contains
    # uniform hydrostatic pressure even with a jump in material density at g=0.
    solver.alpha[:] = 0.
    solver.alpha[:15] = 1.
    solver.alpha[15] = .25
    solver.p.zero_()
    solver._update_properties()
    result = replay(solver, .0001, split_error=True, **profile)
    assert abs(result["skirt_error_m2"]["closure"]) < 1.e-14
    if profile:
        assert result["peak_speed_correction_m_s"] == 0.
    assert result["overlap"]["full"]["geometric_jaccard"] == pytest.approx(1., abs=1.e-12)
    for key in ("restricted_fine", "coarse_transport"):
        assert abs(result[key]["gas_drift_m2"]) < 1.e-13
        assert result[key]["skirt_m2"] == pytest.approx(result["initial_skirt_m2"], abs=1.e-12)


def test_restricted_uniform_translation_matches_the_analytic_moving_slab():
    from tensorfvm.vof_plic import advect_plic

    n = 32
    h = 1./n
    dt = .3*h
    left = torch.arange(n, dtype=torch.float64)*h

    def slab(displacement):
        a = torch.maximum(left, left.new_tensor(.18 + displacement))
        b = torch.minimum(left+h, left.new_tensor(.62 + displacement))
        return ((b-a).clamp_min(0.)/h)[None, :].repeat(n, 1)

    fine = slab(0.)
    coarse = coarsen_cells(fine)
    u = fine.new_ones((n, n+1))
    v = fine.new_zeros((n+1, n))
    U, V = coarsen_faces(u, v)
    for step in range(7):
        order = "yx" if step % 2 else "xy"
        fine = advect_plic(fine, u, v, dt, h, h, order=order, conservative_bounds=True, split_compression=True)
        coarse = advect_plic(coarse, U, V, dt, 2*h, 2*h, order=order, conservative_bounds=True, split_compression=True)
    torch.testing.assert_close(fine, slab(7*dt), rtol=0., atol=1.e-13)
    torch.testing.assert_close(coarse, coarsen_cells(slab(7*dt)), rtol=0., atol=1.e-13)


def test_reset_error_recovers_known_subface_counterflow_in_one_step():
    from types import SimpleNamespace

    from tensorfvm.vof_plic import advect_plic

    h = 1./32
    alpha = torch.ones((64, 32), dtype=torch.float64)
    alpha[25:28, 8] = 0.
    u = alpha.new_zeros((64, 33))
    v = alpha.new_zeros((65, 32))
    v[:, 8] = 1.
    v[:, 9] = -1.
    dt = h/4.
    state = SimpleNamespace(time=0., alpha=alpha, dx=h, dy=h, u=u, v=v, stable_time_step=lambda: dt,
                            tp=SimpleNamespace(plic_reconstruction="youngs"), plic_flux_ledger={})

    def step(delta):
        state.alpha = advect_plic(state.alpha, u, v, delta, h, h, flux_ledger=state.plic_flux_ledger,
                                  split_compression=True, conservative_bounds=True)
        state.time += delta

    state.step = step
    result = replay(state, dt, split_error=True)
    budget = result["skirt_error_m2"]
    # At the cut, one pure gas subface moves up and its pure liquid
    # neighbour moves down. The common coarse face has zero normal speed.
    assert budget["terminal_excess"] == pytest.approx(h*dt, abs=1.e-15)
    assert budget["single_step"]["upward"] == pytest.approx(h*dt, abs=1.e-15)
    assert max(abs(x) for x in budget["accumulated_state"].values()) == 0.
    assert abs(budget["closure"]) < 1.e-15


def test_evolving_moment_band_replay_preserves_a_stationary_plane_and_its_moments():
    from scripts.verify_hysing_evolving_moment_bands import replay as replay_moments

    solver = make_hysing_solver(2, 16, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True)
    solver.tp.gravity = 0.
    solver.alpha[:] = 0.
    solver.alpha[:15] = 1.
    solver.alpha[15] = .25
    solver.p.zero_()
    solver._update_properties()
    result = replay_moments(solver, .0001, anisotropic_bands=True)
    assert set(result["profiles"]) == {"baseline", "centroid", "anisotropic"}
    for profile in result["profiles"].values():
        assert abs(profile["skirt_budget_defect_m2"]) < 1.e-14
        assert profile["regions"]["full"]["area_l1_m2"] < 1.e-14
        assert max(profile["regions"]["full"]["local_moment_l1_m3"]) < 1.e-14
