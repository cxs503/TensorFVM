import numpy as np
import pytest

from scripts.compare_hysing_reference_envelope import positive_intervals


def test_crossing_and_switching_nearest_reference_inside_one_interval():
    # The envelope gap is a triangle: positive between 1/4 and 3/4, peaking at 1/2.
    gaps = np.array([[-1., 3.], [3., -1.], [4., 4.]])
    assert positive_intervals(np.array([0., 2.]), gaps) == pytest.approx(
        dict(time_s=1., integrated_gap=.5, maximum_gap=1.))


def test_coincident_reference_and_ties_stay_inside():
    gaps = np.array([[0., 0., 0.], [1., 0., 1.], [2., 0., 2.]])
    assert positive_intervals(np.array([0., .5, 1.]), gaps) == dict(time_s=0., integrated_gap=0., maximum_gap=0.)
