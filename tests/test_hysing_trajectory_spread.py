import math
import numpy as np
import pytest

from scripts.verify_hysing_trajectory_spread import decompose


def test_reference_offsets_and_linear_solver_drift_on_irregular_knots():
    t = np.array([0., .01, .8, 1.])
    result = decompose(t, 2*t, [t-.5, t, t+.5])
    assert result["reference_rms_floor"] == pytest.approx(math.sqrt(1./6.))
    assert result["solver_to_mean_rms"] == pytest.approx(math.sqrt(1./3.))
    assert result["pooled_rms"] == pytest.approx(math.sqrt(.5))
