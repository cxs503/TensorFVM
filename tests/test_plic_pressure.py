import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from tensorfvm.plic_pressure import project_plic_velocity, solve_plic_pressure  # noqa: E402
from tensorfvm.planar_pressure import project_planar_velocity  # noqa: E402


@pytest.mark.parametrize("boundary_x", [0.5, 0.44])
def test_pure_grid_face_and_mixed_cell_pressure_transmission(boundary_x):
    h = 1 / 16
    y, x = (np.indices((18, 16)) + 0.5) * h
    fraction = np.clip(0.5 + (x - boundary_x) / h, 0.0, 1.0)
    rho = np.where(x < boundary_x, 1.0, 1000.0)
    p = -rho * (x - boundary_x) - y
    result = solve_plic_pressure(p, np.zeros_like(p), h, fraction, [1.0, 1000.0])
    np.testing.assert_allclose(result.pressure, p, atol=2e-8, rtol=0.0)
    np.testing.assert_allclose(result.acceleration_x, 1.0, atol=1e-8, rtol=0.0)
    expected = fraction[:-1] / 1000 + (1 - fraction[:-1])
    np.testing.assert_allclose(result.acceleration_y, expected, atol=1e-8, rtol=0.0)


@pytest.mark.parametrize("liquid", [0.0, 1.0])
def test_pure_phase_and_fraction_shape(liquid):
    rng = np.random.default_rng(11)
    u, v = rng.normal(size=(5, 8)), rng.normal(size=(6, 7))
    u[:, [0, -1]] = 0
    v[[0, -1], :] = 0
    f = np.full((5, 7), liquid)
    out = project_plic_velocity(u, v, 0.05, 0.12, f, [1.0, 10.0])
    rho = 10.0 if liquid else 1.0
    reference = project_planar_velocity(
        u, v, 0.05, 0.12, [0.3, 0.2], [1.0, 0.0], [rho, rho]
    )
    np.testing.assert_array_equal(out.u, reference.u)
    np.testing.assert_array_equal(out.v, reference.v)
    with pytest.raises(ValueError, match="match"):
        project_plic_velocity(u, v, 0.05, 0.12, f[:, :-1], [1.0, 10.0])


def test_invalid_fraction():
    with pytest.raises(ValueError, match="liquid fractions"):
        solve_plic_pressure(
            None, np.zeros((5, 5)), 0.1, np.full((5, 5), 1.0001), [1.0, 10.0]
        )
