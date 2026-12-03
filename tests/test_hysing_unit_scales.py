import math

import pytest

from tensorfvm.twophase_gap.hysing_standard import (
    HysingUnitScales, compare_hysing_trajectory, make_hysing_solver,
)


@pytest.mark.parametrize("value", [0., -1., math.inf, math.nan])
def test_invalid_base_units(value):
    with pytest.raises(ValueError, match="positive and finite"):
        HysingUnitScales(.5, value, 1024.)


def test_explicit_units_restore_si_trajectory():
    curves = {"test": {"centroid_y_m": [(0., .5), (.002, .5)],
                       "rise_velocity_m_s": [(.002, 0.)]}}
    units = HysingUnitScales(.25, .5, 1024.)
    with pytest.raises(ValueError, match="choose"):
        make_hysing_solver(1, 4, "plic", bubble_units=True, unit_scales=units)
    reference = make_hysing_solver(1, 4, "plic", exact_disc=True)
    scaled = make_hysing_solver(1, 4, "plic", unit_scales=units, exact_disc=True)
    assert reference.tp.sigma == scaled.tp.sigma * 1024. * .5**2 * .25
    assert reference.tp.mu_gas == scaled.tp.mu_gas * 1024. * .5 * .25
    expected = compare_hysing_trajectory(reference, curves, .002)
    actual = compare_hysing_trajectory(scaled, curves, .002)
    assert len(expected) == len(actual) == 3
    for row, baseline in zip(actual, expected):
        assert row["bracket_s"] == pytest.approx(baseline["bracket_s"], abs=1e-14)
        assert row["signed_errors"] == pytest.approx(baseline["signed_errors"], abs=1e-12)
