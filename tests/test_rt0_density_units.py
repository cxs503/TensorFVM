import pytest

pytest.importorskip("scipy.sparse")
from scripts.verify_rt0_independent_clocks import run


def test_independent_unit_clocks_restore_pressure_and_velocity():
    row = run(8, .02, 1000., model="rt0_specific_clock")
    assert row["si_steps"] == row["converted_steps"] >= 2
    assert row["first_different_accepted_clock"] is None
    assert row["final_fraction_difference"] == 0.
    assert row["final_velocity_difference_m_s"] == 0.
    assert row["final_pressure_difference_Pa"] < 1e-8


@pytest.mark.parametrize("duration", [0., -1., float("nan")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        run(8, duration, 1000.)
