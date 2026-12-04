import math
from fractions import Fraction

import pytest
from tensorfvm.twophase_gap.hysing_rt0 import _floor_physical_step, make_hysing_rt0_solver
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales


@pytest.mark.parametrize("bits", [1, 8, 53])
@pytest.mark.parametrize("value", [5e-324, 3e-310, .000973, math.nextafter(.25, 0.), .25,
                                   math.nextafter(.25, 1.), 1e240])
def test_bin_is_largest_admissible_step(value, bits):
    step = _floor_physical_step(value, bits)
    exp = math.frexp(value)[1] - bits
    bin_width = Fraction(2) ** exp
    index = Fraction(step) / bin_width
    assert index.denominator == 1 and 0 < step <= value
    assert Fraction(step) + bin_width > Fraction(value)


@pytest.mark.parametrize("use_si", [True, False])
def test_scaled_factory_keeps_estimated_stability_limit(use_si):
    for scale in [HysingUnitScales(1., 1., 1.), HysingUnitScales(.5, .7, 1000.)]:
        opts = dict(unit_scales=scale, formulation="rt0_capillary",
                    canonical_material_units=True, si_step_estimator=use_si)
        original = make_hysing_rt0_solver(2, 8, **opts).stable_time_step()
        candidate = make_hysing_rt0_solver(2, 8, **opts, step_significand_bits=8).stable_time_step()
        assert (1 - 2**-7)*original <= candidate <= original
        if scale.length_m == 1.:
            assert candidate == _floor_physical_step(original, 8)


@pytest.mark.parametrize("invalid", [0, 54, 3.5, True])
def test_invalid_precision_is_rejected(invalid):
    with pytest.raises(ValueError, match="significand"):
        make_hysing_rt0_solver(2, 8, formulation="rt0_capillary",
                               canonical_material_units=True, step_significand_bits=invalid)
