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
