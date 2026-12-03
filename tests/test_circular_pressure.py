import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from tensorfvm.circular_pressure import (
    project_circular_velocity,
    solve_circular_pressure,
)  # noqa: E402
from tensorfvm.planar_pressure import project_planar_velocity  # noqa: E402


@pytest.mark.parametrize("centre", [(0.43, 0.48), (0.5, 0.5)])
def test_radial_quadratic_pressure_transmission(centre):
    h = 0.04
    y, x = (np.indices((29, 25)) + 0.5) * h
    rx, ry = x - centre[0], y - centre[1]
    radius = 0.23
    d2 = rx**2 + ry**2 - radius**2
    p = np.where(d2 <= 0.0, 1.0, 1000.0) * d2
    out = solve_circular_pressure(
        p, np.full_like(p, -4.0), h, centre, radius, [1.0, 1000.0]
    )
    np.testing.assert_allclose(out.pressure, p, atol=2e-8, rtol=0)
    np.testing.assert_allclose(
        out.acceleration_x, -2 * (rx[:, :-1] + h / 2), atol=4e-8, rtol=0
    )
    np.testing.assert_allclose(
        out.acceleration_y, -2 * (ry[:-1] + h / 2), atol=4e-8, rtol=0
    )


def test_circle_uniform_limit_matches_sealed_cartesian_projection():
    rng = np.random.default_rng(14)
    u, v = rng.normal(size=(12, 15)), rng.normal(size=(13, 14))
    u[:, [0, -1]] = 0
    v[[0, -1]] = 0
    circle = project_circular_velocity(u, v, 0.02, 0.1, [0.6, 0.6], 0.3, [4.0, 4.0])
    plane = project_planar_velocity(u, v, 0.02, 0.1, [0.6, 0.6], [0.0, 1.0], [4.0, 4.0])
    for field in ("u", "v", "pressure"):
        np.testing.assert_array_equal(getattr(circle, field), getattr(plane, field))


def test_unresolved_radius():
    with pytest.raises(ValueError, match="radius"):
        solve_circular_pressure(
            None, np.zeros((8, 8)), 0.25, [1.0, 1.0], 0.01, [1.0, 1000.0]
        )


@pytest.mark.parametrize("tension", [-1.0, np.inf, np.nan])
def test_invalid_surface_tension(tension):
    with pytest.raises(ValueError, match="surface tension"):
        solve_circular_pressure(
            None,
            np.zeros((8, 8)),
            0.1,
            [0.4, 0.4],
            0.3,
            [1.0, 1000.0],
            surface_tension=tension,
        )


def test_static_young_laplace_balance_in_sealed_tank():
    h = 0.04
    y, x = (np.indices((25, 25)) + 0.5) * h
    inside = np.hypot(x - 0.5, y - 0.5) <= 0.25
    result = project_circular_velocity(
        np.zeros((25, 26)),
        np.zeros((26, 25)),
        0.01,
        h,
        [0.5, 0.5],
        0.25,
        [1.0, 1000.0],
        surface_tension=1.96,
    )
    assert abs(result.pressure.mean()) < 1e-12
    np.testing.assert_allclose(
        result.pressure, 7.84 * (inside - inside.mean()), rtol=0, atol=1e-12
    )
    assert not result.u.any() and not result.v.any()
