import pytest
from scripts.verify_hysing_isolated_flux import gas_strip_bounds, centred_disk_flux, probe


def test_sharp_interval_large_and_small_donor():
    assert gas_strip_bounds(.8,.4)==pytest.approx((.2,.4))
    assert gas_strip_bounds(.02,.4)==pytest.approx((0.,.02))


def test_centred_disk_has_equal_opposite_flux_at_half_width():
    result=probe(.02,.5)
    assert result["centred_disk"]==pytest.approx(.01)
    assert centred_disk_flux(.02,.25)==0.
    assert centred_disk_flux(.02,.75)==pytest.approx(.02)
