import pytest
from scripts.hysing_vertical_transport import vertical_transport_distance


def test_shift_and_independent_normalization():
    d = vertical_transport_distance([2,0,0], [0,0,3], .25)
    assert d["wasserstein_m"] == d["upward_m"] == .5
    assert d["downward_m"] == 0.
    assert d["reference_minus_numerical_centroid_m"] == .5


def test_equal_centroid_with_a_cdf_crossing_inside_the_middle_row():
    d = vertical_transport_distance([1,0,1], [0,2,0], 1.)
    assert d["upward_m"] == d["downward_m"] == .375
    assert d["wasserstein_m"] == .75
    assert d["reference_minus_numerical_centroid_m"] == 0.


def test_empty_reference_has_no_normalized_transport_distance():
    with pytest.raises(ValueError):
        vertical_transport_distance([1], [0], 1.)
