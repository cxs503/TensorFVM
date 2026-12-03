import torch
import pytest
from scripts.hysing_reflection_audit import split_energy


@pytest.mark.parametrize("width",[4,5])
def test_known_even_and_odd_errors_are_exchanged_for_normal_velocity(width):
    x = torch.arange(width,dtype=torch.float64) - (width-1)/2
    field = (2.+x).repeat(3,1)
    odd_energy = float(x.square().mean())
    assert split_energy(field,1) == pytest.approx((4.,odd_energy))
    assert split_energy(field,-1) == pytest.approx((odd_energy,4.))
    assert split_energy(torch.zeros_like(field),1) == (0.,0.)
