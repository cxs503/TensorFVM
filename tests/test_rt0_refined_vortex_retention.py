import numpy as np
import pytest

pytest.importorskip("scipy.sparse")

from scripts.verify_rt0_refined_vortex_retention import initial_faces, measure, restrict


def test_area_flux_restriction_preserves_visible_mode_and_eliminates_cell_mode():
    for mode in (1, 4):
        coarse = restrict(*initial_faces(16, mode), 4, 4)
        expected = initial_faces(4, mode)
        for reduced, exact in zip(coarse, expected):
            np.testing.assert_allclose(reduced, exact, atol=1.e-15)


def test_retained_child_faces_recover_invisible_viscous_mode():
    coarse, refined = [measure(4, r, 4) for r in (2, 4)]
    assert refined["fine_absolute_error"] < coarse["fine_absolute_error"] / 4
    assert refined["fine_amplitude"] > .85
    assert refined["parent_amplitude"] is None
    assert refined["initial_parent_peak_m_s"] < 1.e-14
    assert refined["final_parent_peak_m_s"] < 1.e-14
