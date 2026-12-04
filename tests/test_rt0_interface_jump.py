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


def test_curvature_exchange_is_conservative_bounded_and_excludes_pure_cells():
    from tensorfvm.rt0_interface import _smooth_cut_curvature

    weights = np.array([[.25,.125,0.], [0.,0.,.125]])
    curvature = np.array([[2.,10.,-40.], [12.,20.,100.]])
    result = _smooth_cut_curvature(curvature, weights)
    # Across the single active pair the weighted transfer is 0.125 Pa/m.
    expected = np.array([[2.5,9.,-40.], [12.,20.,100.]])
    np.testing.assert_array_equal(result, expected)
    assert np.sum(weights*result) == np.sum(weights*curvature)
    np.testing.assert_array_equal(_smooth_cut_curvature(curvature.T,weights.T),expected.T)
    np.testing.assert_array_equal(_smooth_cut_curvature(np.ones_like(curvature),weights),1.)


def test_wave_traction_quadrature_integrates_affine_residual_on_flat_interface():
    from scripts.verify_rt0_wave_traction import errors

    x = np.arange(33)/32.
    nodes = np.broadcast_to(x, (33,33))
    result = errors(nodes,1./32.,0.,0.,1.96,12)
    assert result["length_m"] == pytest.approx(.75,abs=1.e-14)
    assert result["mean_error_pa"] == pytest.approx(.5,abs=1.e-14)
    assert result["rms_error_pa"] == pytest.approx(np.sqrt(.5**2+.75**2/12.),abs=1.e-14)


def test_graph_supported_vertices_resolve_nonuniform_wave_pressure():
    from scripts.verify_rt0_wave_traction import errors
    from scripts.verify_capillary_wave_geometry import cosine_fractions
    from tensorfvm.rt0_interface import vertex_jump

    values = []
    for n in (32, 64):
        alpha = cosine_fractions(n, .07, 2*np.pi, .31)
        nodes = vertex_jump(alpha, 1/n, 1.96, fourth_order=True, graph_vertices=True)
        values.append(errors(nodes, 1/n, .07, .31, 1.96, 12)["rms_error_pa"])
    assert values[0] < .03
    assert values[1] < values[0]/3.8


def test_cubic_graph_vertices_resolve_wave_in_both_grid_orientations():
    from scripts.verify_capillary_wave_geometry import cosine_fractions
    from scripts.verify_rt0_wave_traction import errors
    from tensorfvm.rt0_interface import vertex_jump

    alpha = cosine_fractions(32, .07, 2*np.pi, .31)
    def nodes(a):
        return vertex_jump(a, 1/32, 1.96, fourth_order=True, cubic_graph_vertices=True)
    pressure = nodes(alpha)
    np.testing.assert_allclose(nodes(alpha.T).T, pressure, rtol=0., atol=1.e-11)
    assert errors(pressure, 1/32, .07, .31, 1.96, 12)["rms_error_pa"] < .014
