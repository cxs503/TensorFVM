import math

import numpy as np
import pytest

from scripts.verify_hysing_trajectory_spread import speed_components


@pytest.mark.parametrize("actual,ref,bias,amplitude,shape", [
    (lambda t: 2+2*t, lambda t: t, 2.5, 1/math.sqrt(12), 0.),
    (lambda t: 1-t, lambda t: t, 0., 0., 1/math.sqrt(3)),
    (lambda t: np.full_like(t, 3.), lambda t: t, 2.5, -1/math.sqrt(12), 0.),
    (lambda t: np.full_like(t, .3), lambda t: np.full_like(t, .3), 0., 0., 0.),
])
def test_exact_speed_components_on_unequal_intervals(actual, ref, bias, amplitude, shape):
    t = np.array([0., .09, .55, 1.])
    result = speed_components(t, actual(t), ref(t))
    assert result["mean_bias_m_s"] == pytest.approx(bias, abs=1e-14)
    assert result["standard_deviation_difference_m_s"] == pytest.approx(amplitude, abs=1e-14)
    assert result["shape_rms_m_s"] == pytest.approx(shape, abs=1e-14)
    assert result["rms_m_s"] == pytest.approx(math.sqrt(bias*bias + amplitude*amplitude + shape*shape))
