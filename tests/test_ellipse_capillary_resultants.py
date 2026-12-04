import numpy as np
import pytest

from scripts.verify_ellipse_capillary_resultants import arc_resultants


@pytest.mark.parametrize("cells,angle", [(1, 0.), (16, .41), (48, 1.1)])
def test_circle_has_exact_constant_curvature_cell_force(cells, angle):
    r = .22
    normal, force = arc_resultants(cells, (r,r), angle, (.48,.53))
    np.testing.assert_allclose(force, -normal/r, atol=4e-15)


def test_quarter_ellipse_tangent_jump_and_integrated_normal():
    # The upper right quadrant fits inside one cell of a 2x2 grid.
    normal, force = arc_resultants(2, (.3,.1), 0., (.5,.5))
    np.testing.assert_allclose(normal[1,1], [.1,.3], atol=1e-15)
    np.testing.assert_allclose(force[1,1], [-1.,-1.], atol=1e-15)
    np.testing.assert_allclose(force.sum(axis=(0,1)), 0., atol=1e-15)


def test_force_budget_keeps_unrepresentable_force_at_zero_normal():
    from scripts.verify_ellipse_capillary_resultants import scalar_force_budget

    normal = np.array([[1.,0.],[0.,0.]])
    exact = np.array([[2.,3.],[-1.,2.]])
    force = np.array([[3.,0.],[0.,0.]])
    budget = scalar_force_budget(normal, exact, force)
    assert budget["minimum_relative_l2"] == pytest.approx(np.sqrt(14/18))
    assert budget["scalar_fit_relative_l2"] == pytest.approx(np.sqrt(1/18))
    assert budget["scalar_share_of_squared_error"] == pytest.approx(1/15)
