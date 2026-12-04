import pytest
from scripts.verify_hysing_height_arrival import first_passages


def test_first_passage_interpolates_independent_velocity_before_recrossing():
    events = first_passages([0, 2, 3, 4, 6], [0, 1, 1, 0, 2], [2, 4, 8, 4, 6], [.25, 1., 2.])
    assert [(e["time_s"], e["speed_m_s"]) for e in events] == [(.5, 2.5), (2., 4.), (6., 6.)]


@pytest.mark.parametrize("times,heights", [([0, 0], [.5]), ([0, 1], [0]),
                                          ([0, 1], [1.1]), ([0, 1], [float("nan")])])
def test_invalid_clock_or_unobserved_crossing(times, heights):
    with pytest.raises(ValueError):
        first_passages(times, [0, 1], [1, 1], heights)
