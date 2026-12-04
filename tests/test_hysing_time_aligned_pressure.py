import pytest
import torch

from scripts.verify_hysing_time_aligned_pressure import interpolate


def test_affine_time_history_on_irregular_clock():
    slope = torch.tensor([3., -2.], dtype=torch.float64)
    def field(time):
        return 7. + time*slope
    for t in (.31, .42, .9):
        torch.testing.assert_close(interpolate(field(.31),field(.9),.31,.9,t),field(t))
    with pytest.raises(ValueError):
        interpolate(field(.31),field(.9),.31,.9,.30)
