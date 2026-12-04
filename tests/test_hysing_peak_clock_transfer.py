import numpy as np
import pytest

from scripts.verify_hysing_peak_clock_transfer import compare_clocks, rms_mm_s


def test_transfer_distinguishes_a_fixed_delay_from_opposite_shifts():
    t = np.array([0., .6, 1.4, 2.1, 3.])
    v = np.array([0., .25, .2, .24, .21])
    ref = t.copy()
    ref[1:-1] += .1
    rows = compare_clocks(t, v, ref, v)
    assert rows[1]["first_shift_rms_mm_s"] < rows[1]["physical_rms_mm_s"]
    ref[3] = 2.
    rows = compare_clocks(t, v, ref, v)
    assert rows[1]["first_shift_rms_mm_s"] > rows[1]["physical_rms_mm_s"]
    assert rows[1]["local_shift_rms_mm_s"] < rows[1]["physical_rms_mm_s"]


def test_exact_linear_error_and_no_extrapolation():
    t = np.array([0., 1., 2., 3.])
    assert rms_mm_s(t, t, t, t, 1., 2., .1) == pytest.approx(100.)
    with pytest.raises(ValueError, match="invalid time range"):
        rms_mm_s(t, t, t, t, 0., 1., .1)
