import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_interface_jump import constant_jump, line_work, restoring
from tensorfvm.rt0_pressure import project_rt0_velocity


def test_oblique_jump_pairs_with_the_segment_normal_velocity():
    assert line_work()["absolute_error_W_m"] < 2e-14


@pytest.mark.parametrize("refinement", [1, 2])
def test_static_jump_and_linear_restoring_acceleration(refinement):
    equilibrium = constant_jump(refinement)
    assert equilibrium["pressure_error_Pa"] < 1e-11
    assert equilibrium["velocity_m_s"] < 1e-13
    coarse, fine = (restoring(n, refinement, 1000.) for n in (16,32))
    assert fine["relative_error"] < coarse["relative_error"] / 3.8
    assert fine["off_mode_acceleration_m_s2"] < 1e-13


@pytest.mark.parametrize("nodes", [np.ones((3,3)), np.full((4,4), np.nan)])
def test_jump_requires_finite_parent_vertex_values(nodes):
    with pytest.raises(ValueError, match="parent vertices"):
        project_rt0_velocity(np.zeros((3,4)), np.zeros((4,3)), .01, .1, np.ones((3,3)), (1.,10.),
                             interface_pressure_jump=nodes)


def test_circle_quadrature_matches_bilinear_harmonic_and_constant_bias():
    from scripts.verify_hysing_circle_traction import circle_moments

    spacing, radius = .05, .24
    centre = (.487, .521)
    x = spacing*np.arange(21)-centre[0]
    y = spacing*np.arange(23)-centre[1]
    # At the circle xy=(R²/2)sin(2θ). Its mean vanishes and RMS is R²/sqrt(8).
    q = -7.84 + .3 + y[:,None]*x
    obs = circle_moments(q,spacing,centre,radius,-7.84)
    assert obs["bias_pa"] == pytest.approx(.3,abs=1.e-13)
    assert obs["spread_pa"] == pytest.approx(radius**2/np.sqrt(8),abs=1.e-13)
    assert obs["rms_error_pa"] == pytest.approx(np.hypot(.3,radius**2/np.sqrt(8)),abs=1.e-13)
