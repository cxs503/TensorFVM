import pytest
from scripts.compare_hysing_centroid_alignment import cell_fractions, vertical_alignment


def test_prescribed_vertical_translation_and_residual_shape_error():
    box = [[(.25,.25), (.75,.25), (.75,.5), (.25,.5)]]
    dx = .125
    ref = cell_fractions(box, 8, 16, dx, dx)
    gas = ref.roll(2, dims=0)
    measured = vertical_alignment(gas, box, ref, dx)
    assert measured["shift_m"] == pytest.approx(.25)
    assert measured["raw_l1_m2"] == pytest.approx(.25)
    assert measured["aligned_l1_m2"] < 1e-14
    gas[:, 3] = 0.
    gas[:, 1] = gas[:, 2]
    deformed = vertical_alignment(gas, box, ref, dx)
    assert deformed["shift_m"] == pytest.approx(.25)
    assert deformed["aligned_l1_m2"] == pytest.approx(.0625)
