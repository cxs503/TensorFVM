import numpy as np
import pytest
from scripts.verify_hysing_projected_distance import projected_distance


@pytest.mark.parametrize(
    "a,b,w,shift",
    [
        ([0, 2, 0], [6, 0, 0], 1, 1),
        ([1, 0, 1], [0, 2, 0], 0.75, 0),
        ([1, 0, 0, 0, 1], [1, 0, 0, 0, 1], 0, 0),
    ],
)
def test_uniform_bin_transport(a, b, w, shift):
    result = projected_distance(np.array(a), np.array(b), 0.5)
    assert result["distance_m"] == pytest.approx(w * 0.5)
    assert result["solver_minus_reference_centroid_m"] == pytest.approx(shift * 0.5)
