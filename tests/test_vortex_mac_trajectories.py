import numpy as np
import pytest

from scripts.verify_vortex_mac_trajectories import trace


def test_affine_divergence_free_flow_crosses_cells_and_reverses():
    h = .125
    nodes = np.arange(9)*h
    u = np.broadcast_to(.25 + nodes, (8, 9))
    v = np.broadcast_to((.25 - nodes)[:, None], (9, 8))
    start = np.array([[.125, .75], [.25, .4], [.09, .25]])
    fixed = np.array([-.25, .25])
    expected = fixed + (start-fixed)*np.exp([.6, -.6])
    moved = trace(start, u, v, h, .6)
    np.testing.assert_allclose(moved, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(trace(moved, u, v, h, -.6), start, rtol=0, atol=1e-14)


def test_tangential_speed_changes_after_exact_face_crossing():
    u = np.ones((2, 3))
    v = np.tile([0., .5], (3, 1))
    start = np.array([[.75, .5]])
    np.testing.assert_allclose(trace(start, u, v, 1., .75), [[1.5, .75]], atol=1e-14)
    with pytest.raises(ValueError, match="left the mesh"):
        trace(start, u, v, 1., 2.)


def test_simultaneous_corner_crossing_and_stationary_markers():
    u, v = np.ones((4, 5)), np.ones((5, 4))
    np.testing.assert_allclose(trace([[.5, .5]], u, v, 1., 2.), [[2.5, 2.5]], atol=1e-14)
    start = [[1., 1.]]
    np.testing.assert_array_equal(trace(start, u*0, v*0, 1., 4.), start)
