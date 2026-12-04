import numpy as np
import pytest

from scripts.verify_hysing_area_conservation import DISK, area_history


def test_constant_offset_and_interpolated_terminal_drift():
    t = np.array([0., 2., 4.])
    a = DISK + np.array([2., 2., 6.])*1e-4
    stats = area_history(t, a)
    assert stats["first_offset_cm2"] == pytest.approx(2.)
    assert stats["end_offset_cm2"] == pytest.approx(4.)
    assert stats["peak_abs_drift_from_first_cm2"] == pytest.approx(2.)


def test_missing_area_is_distinct_from_constant_positive_area():
    t = np.array([0., 3.])
    assert area_history(t, np.zeros(2)) is None
    assert area_history(t, np.full(2, DISK))["peak_abs_drift_from_first_cm2"] == 0.
    with pytest.raises(ValueError):
        area_history(t, np.array([0., DISK]))
