import numpy as np
import pytest

from scripts.verify_hysing_projected_reference_floor import reference_floor


def test_median_translated_uniform_bins_attains_bound():
    profiles = dict(a=np.array([2,0,0]), b=np.array([0,1,0]), c=np.array([0,0,4]))
    pairs, floor = reference_floor(profiles, .5)
    assert pairs == pytest.approx({"a/b": .5, "a/c": 1., "b/c": .5})
    assert floor == pytest.approx(1/3)


def test_coincident_references_have_zero_floor():
    _, floor = reference_floor(dict.fromkeys("abc", np.array([1,0,1])), .5)
    assert floor == 0.
