import numpy as np
import pytest

from scripts.hysing_vertical_transport import vertical_transport_bounds


def test_exact_translation_and_attainable_partial_cell_profile():
    # Gas fills the bottom row and the reference fills the top row, 2 m away.
    for n in (4, 32):
        reference = np.r_[np.zeros(n), np.ones(n)]
        bounds = vertical_transport_bounds([[1.], [0.]], reference, 2., n)
        assert bounds['minimum_lower_m'] <= 2. <= bounds['uniform_upper_m']
        assert bounds['uniform_upper_m'] - bounds['minimum_lower_m'] <= 4./n
    # A quarter-filled cell can reproduce a reference occupying its top quarter.
    assert vertical_transport_bounds([[.25]], [0.,0.,0.,1.], 1., 4)['minimum_lower_m'] == 0.
    with pytest.raises(ValueError):
        vertical_transport_bounds([[1.1]], [1.], 1., 1)
