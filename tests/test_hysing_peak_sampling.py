import numpy as np
import pytest

from scripts.compare_hysing_peak_sampling import event


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_reference_clock_can_miss_a_linear_hat_extremum(sign):
    a = event(
        np.array([0.0, 0.5, 1.0]),
        sign * np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.4, 1.0]),
        sign * np.array([0.0, 0.7, 0.0]),
        0.1,
        0.9,
        sign > 0,
    )
    assert a["solver"]["time_s"] == 0.5
    assert a["solver_on_reference_clock"]["time_s"] == 0.4
    assert a["native_minus_reference"] == pytest.approx(sign * 0.3)
    assert a["sampling_change"] == pytest.approx(-sign * 0.2)
    assert a["aligned_minus_reference"] == pytest.approx(sign * 0.1)


def test_extremum_at_window_cut_is_interpolated_on_both_clocks():
    t = np.array([0.0, 1.0, 2.0])
    r = np.array([0.0, 0.75, 2.0])
    a = event(t, t, r, r, 0.25, 1.5, True)
    assert (
        a["solver"]
        == a["solver_on_reference_clock"]
        == a["reference"]
        == {"time_s": 1.5, "value": 1.5}
    )


def test_circularity_is_invariant_to_the_computational_length_unit():
    import torch
    from tensorfvm.twophase_gap.hysing_gate import bubble_metrics

    a = torch.ones((16, 12), dtype=torch.float64)
    a[4:10, 3:8] = 0.0
    expected = bubble_metrics(a, 0.125, 0.0625)["circularity"]
    assert expected > 0.0
    for unit in (2.0**-48, 2.0**48):
        assert bubble_metrics(a, 0.125 / unit, 0.0625 / unit)["circularity"] == expected
    assert bubble_metrics(torch.zeros_like(a), 0.125, 0.0625)["circularity"] == 0.0
