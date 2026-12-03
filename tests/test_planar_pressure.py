import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from tensorfvm.planar_pressure import solve_planar_pressure  # noqa: E402


def problem(shape=(11, 15)):
    y, x = (np.indices(shape) + 0.5) / 16
    n = np.array([0.6, 0.8])
    origin = [0.40, 0.37]
    d = (x - origin[0]) * n[0] + (y - origin[1]) * n[1]
    t = -(x - origin[0]) * n[1] + (y - origin[1]) * n[0]
    rho = np.where(d <= 0, 1000.0, 1.0)
    return -rho * d - t, np.zeros_like(x), 1 / 16, origin, n, [1000.0, 1.0]


@pytest.mark.parametrize("order", [1, 2])
def test_affine_interface_pressure_on_rectangular_grid(order):
    exact, source, h, origin, n, rho = problem()
    rim = exact.copy()
    rim[1:-1, 1:-1] = np.nan
    result = solve_planar_pressure(rim, source, h, origin, n, rho, order=order)
    np.testing.assert_allclose(result.pressure, exact, rtol=0, atol=2e-8)
    residual = (
        np.diff(result.acceleration_x, axis=1)[1:-1]
        + np.diff(result.acceleration_y, axis=0)[:, 1:-1]
    ) / h
    np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-8)
    reverse = solve_planar_pressure(
        rim + 1024, source, h, origin, -n, rho[::-1], order=order
    )
    np.testing.assert_allclose(
        reverse.pressure - 1024, result.pressure, atol=2e-8, rtol=0
    )
    np.testing.assert_allclose(
        reverse.acceleration_x, result.acceleration_x, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        reverse.acceleration_y, result.acceleration_y, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("shape", [(3, 3), (5, 13)])
def test_uniform_fluid_exact_quadratic(shape):
    y, x = (np.indices(shape) + 0.5) * 0.25
    p = x * x + 2 * y * y
    result = solve_planar_pressure(
        p, np.full_like(p, -3.0), 0.25, [0.0, 0.0], [0.0, 3.0], [2.0, 2.0], order=2
    )
    np.testing.assert_allclose(result.pressure, p, atol=1e-12)
    np.testing.assert_allclose(result.acceleration_x, -(x[:, :-1] + 0.125), atol=1e-12)
    np.testing.assert_allclose(result.acceleration_y, -2 * (y[:-1] + 0.125), atol=1e-12)


@pytest.mark.parametrize(
    "key,value",
    [("spacing", 0), ("densities", [1, 0]), ("normal", [0, 0]), ("order", 0)],
)
def test_invalid_configuration(key, value):
    p, src, h, origin, n, rho = problem((5, 5))
    options = dict(spacing=h, interface_point=origin, normal=n, densities=rho)
    options[key] = value
    with pytest.raises(ValueError):
        solve_planar_pressure(p, src, **options)


def test_high_contrast_cubic_refinement():
    from scripts.verify_planar_pressure_solve import solve

    coarse = solve(16, 1000, 30, 3, order=2)
    fine = solve(64, 1000, 30, 3, order=2)
    assert fine["acceleration_rms_m_s2"] < 1.0e-5
    assert fine["acceleration_rms_m_s2"] < coarse["acceleration_rms_m_s2"] / 8
