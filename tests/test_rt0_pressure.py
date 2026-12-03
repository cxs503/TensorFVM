import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_layered_pressure import measure
from tensorfvm.rt0_pressure import project_rt0_velocity


def test_mixed_solve_energy_identity_and_cut_layer_hydrostatics():
    for r in measure():
        assert r["hydrostatic_pressure_error_Pa"] < 1e-10
        assert r["hydrostatic_speed_m_s"] < 1e-12
        assert r["reference_velocity_error_m_s"] < 1e-10
        assert r["reference_pressure_error_Pa"] < 1e-7
        assert r["relative_energy_balance"] < 1e-12
        assert r["divergence_per_s"] < 1e-11
        assert 0 < r["projected_energy_ratio"] < 1


def test_projection_preserves_a_curl_and_incoming_arrays():
    rng = np.random.default_rng(1007)
    psi = np.pad(rng.uniform(size=(6, 9)), 1)
    u, v = np.diff(psi, axis=0), -np.diff(psi, axis=1)
    alpha = rng.uniform(size=(7, 10))
    inputs = [a.copy() for a in (u, v, alpha)]
    result = project_rt0_velocity(u, v, .1, .03, alpha, (1000., 1.))
    for a, old in zip((u, v, alpha), inputs):
        np.testing.assert_array_equal(a, old)
    np.testing.assert_allclose(result.u, u, atol=1e-12)
    np.testing.assert_allclose(result.v, v, atol=1e-12)
    np.testing.assert_allclose(result.pressure, 0., atol=1e-11)


def test_square_grid_rotation_and_density_units():
    from scripts.verify_plic_ellipse_pressure import ellipse

    rng = np.random.default_rng(99)
    f = ellipse(20, .31, .19)[-1]
    u, v = rng.normal(size=(20, 21)), rng.normal(size=(21, 20))
    u[:, [0, -1]], v[[0, -1]] = 0, 0
    def solve(u, v, alpha, rho, body):
        return project_rt0_velocity(u, v, .01, .05, alpha, rho, body_acceleration=body)
    ref = solve(u, v, f, (1., 1000.), (.3, -.98))
    scaled = solve(u, v, f, (.001, 1.), (.3, -.98))
    np.testing.assert_array_equal(ref.u, scaled.u)
    np.testing.assert_array_equal(ref.v, scaled.v)
    np.testing.assert_allclose(ref.pressure, scaled.pressure * 1000., atol=1e-9)
    swapped = solve(v.T, u.T, f.T, (1., 1000.), (-.98, .3))
    np.testing.assert_allclose(ref.u, swapped.v.T, atol=1e-11)
    np.testing.assert_allclose(ref.v, swapped.u.T, atol=1e-11)
    np.testing.assert_allclose(ref.pressure, swapped.pressure.T, atol=1e-8)


def test_rejects_invalid_fractions_and_nonsealed_walls():
    a, u, v = np.zeros((3, 4)), np.zeros((3, 5)), np.zeros((4, 4))
    with pytest.raises(ValueError):
        project_rt0_velocity(u, v, .01, .1, a - .1, (1., 2.))
    u[1, 0] = .1
    with pytest.raises(ValueError, match="wall"):
        project_rt0_velocity(u, v, .01, .1, a, (1., 2.))


def test_refined_projection_matches_independent_mixed_solution_on_parent_faces():
    for row in measure(refinement=2):
        assert row["reference_velocity_error_m_s"] < 1e-10
        assert row["reference_pressure_error_Pa"] < 1e-7
        assert row["hydrostatic_pressure_error_Pa"] < 1e-10
        assert row["hydrostatic_speed_m_s"] < 1e-12
        assert row["divergence_per_s"] < 1e-11


def test_subdivision_preserves_parent_phase_volume_and_velocity_trace():
    import torch
    from tensorfvm.rt0_pressure import _subdivide
    from tensorfvm.vof_plic import reconstruct

    rng = np.random.default_rng(439)
    a = torch.tensor(rng.uniform(size=(5, 8)))
    a[0, :3] = torch.tensor([0., 1., 1e-14], dtype=a.dtype)
    u, v = rng.normal(size=(5, 9)), rng.normal(size=(6, 8))
    n, c = reconstruct(a, method="elvira", plane_tolerance=0.)
    sub, _, uf, vf = _subdivide(a, n, c, u, v, 3)
    torch.testing.assert_close(sub.reshape(5, 3, 8, 3).mean(dim=(1, 3)), a, atol=3e-15, rtol=0)
    np.testing.assert_allclose(uf[:, ::3].reshape(5, 3, 9).mean(axis=1), u, atol=1e-15)
    np.testing.assert_allclose(vf[::3].reshape(6, 8, 3).mean(axis=2), v, atol=1e-15)
    parent_div = np.diff(u, axis=1) + np.diff(v, axis=0)
    fine_div = 3 * (np.diff(uf, axis=1) + np.diff(vf, axis=0))
    np.testing.assert_allclose(fine_div, np.repeat(np.repeat(parent_div, 3, axis=0), 3, axis=1), atol=3e-15)


@pytest.mark.parametrize("refinement", [0, 1.5, True])
def test_invalid_refinement(refinement):
    with pytest.raises(ValueError, match="refinement"):
        project_rt0_velocity(np.zeros((3, 5)), np.zeros((4, 4)), .01, .1,
                             np.zeros((3, 4)), (1., 1000.), refinement=refinement)
