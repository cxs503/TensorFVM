import numpy as np
import pytest

from scripts.verify_hysing_speed_envelope import envelope


@pytest.mark.parametrize("sign", [1., -1.])
def test_crossing_references_enclose_endpoints_but_not_the_whole_interval(sign):
    t = np.array([0., 1.])
    refs = {k:(t, np.array(curve)*sign) for k,curve in
            (("rising", [0.,2.]), ("falling", [2.,0.]), ("constant", [1.,1.]))}
    measure = envelope((t, np.array([.5,.5])*sign), refs, 0., 1.)
    key = "below_all_s" if sign > 0 else "above_all_s"
    assert measure[key] == pytest.approx(.5)
    assert measure["inside_including_ties_s"] == pytest.approx(.5)
    assert measure["outside_envelope_rms_mm_s"] == pytest.approx(1000/np.sqrt(24))


def test_reference_plateau_and_clipped_window():
    t = np.array([0., .33, 2.])
    curve = t, np.ones(3)
    m = envelope(curve, dict(a=curve,b=curve,c=curve), .2, 1.7)
    assert m["inside_including_ties_s"] == pytest.approx(1.5)
    assert m["outside_envelope_rms_mm_s"] == 0.
