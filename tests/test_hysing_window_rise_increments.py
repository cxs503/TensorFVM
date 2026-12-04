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


def test_gas_weighted_predictor_and_projection_for_linear_staggered_faces():
    import torch
    from scripts.verify_hysing_window_rise_increments import face_increment

    weights = torch.tensor([[.25,.25],[.125,.375]],dtype=torch.float64)
    initial = torch.zeros(3,2,dtype=torch.float64)
    predictor = torch.tensor([[0.,0.],[2.,4.],[4.,8.]],dtype=torch.float64)
    projected = predictor/4
    # Cell averages of predicted vertical speed are (1,2) and (3,6).
    prediction = .25 + .5 + .375 + 2.25
    assert face_increment(initial,predictor,weights) == prediction
    assert face_increment(predictor,projected,weights) == -.75*prediction
    assert face_increment(initial,projected,weights) == .25*prediction
