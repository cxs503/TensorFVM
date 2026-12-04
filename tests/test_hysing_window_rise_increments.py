import numpy as np
import pytest

from scripts.verify_hysing_window_rise_increments import window_change


def test_fractional_window_with_turning_point():
    # A triangular pulse rises with slope 2 until t=.5, then falls with slope -2.
    t = np.array([0., .2, .5, 1.])
    v = np.array([0., .4, 1., 0.])
    assert window_change(t, v, .25, .75) == pytest.approx((.5, 0., .25))
    assert window_change(t, v, .25, .375) == pytest.approx((.5, .25, .125))


def test_window_requires_coverage():
    with pytest.raises(ValueError, match="covered"):
        window_change(np.array([0., 1.]), np.zeros(2), .5, 1.1)
