import numpy as np
import pytest

from scripts.verify_hysing_external_refinement import table_difference


def test_union_of_knots_and_physical_units():
    t = np.array([0., .5, 1.])
    a = np.column_stack([t, [0., 1., 0.], t, t*0+1])
    b = np.zeros((3, 4))
    b[:, 0] = [0., .75, 1.]
    assert table_difference(a, b, 0., 1.) == pytest.approx(
        dict(speed_mm_s=1000/np.sqrt(3), height_mm=1000/np.sqrt(3), circularity=1.))
    with pytest.raises(ValueError, match="invalid time range"):
        table_difference(a, b, 0., 1.1)
