import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from tensorfvm.planar_pressure import project_planar_velocity, solve_planar_pressure  # noqa: E402


@pytest.mark.parametrize("order", [1, 2])
def test_sealed_projection_preserves_walls_and_is_idempotent(order):
    rng = np.random.default_rng(4521)
    u = rng.standard_normal((8, 12))
    v = rng.standard_normal((9, 11))
    u[:, [0, -1]] = 0.0
    v[[0, -1], :] = 0.0
    original = [u.copy(), v.copy()]
    args = (0.02, 0.1, [0.45, 0.35], [0.6, 0.8], [1000.0, 1.0])
    result = project_planar_velocity(u, v, *args, order=order)
    np.testing.assert_array_equal(u, original[0])
    np.testing.assert_array_equal(v, original[1])
    assert np.max(np.abs(np.diff(result.u, axis=1) + np.diff(result.v, axis=0))) < 1e-9
    assert abs(result.pressure.mean()) < 1e-10
    np.testing.assert_array_equal(result.u[:, [0, -1]], u[:, [0, -1]])
    np.testing.assert_array_equal(result.v[[0, -1], :], v[[0, -1], :])
    again = project_planar_velocity(result.u, result.v, *args, order=order)
    np.testing.assert_allclose(again.u, result.u, rtol=0, atol=1e-8)
    np.testing.assert_allclose(again.v, result.v, rtol=0, atol=1e-8)


def test_neumann_source_compatibility_at_small_scales():
    with pytest.raises(ValueError, match="zero net integral"):
        solve_planar_pressure(
            None, np.full((6, 7), 1e-22), 0.2, [0.3, 0.2], [1.0, 0.0], [10.0, 3.0]
        )


def test_nonzero_wall_and_bad_time_step():
    u, v = np.zeros((4, 6)), np.zeros((5, 5))
    with pytest.raises(ValueError, match="time step"):
        project_planar_velocity(u, v, 0.0, 0.2, [0.4, 0.4], [1.0, 0.0], [5.0, 1.0])
    v[0, 2] = 1.0
    with pytest.raises(ValueError, match="wall-normal"):
        project_planar_velocity(u, v, 0.1, 0.2, [0.4, 0.4], [1.0, 0.0], [5.0, 1.0])
