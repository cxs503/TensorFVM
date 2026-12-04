import pytest
import torch
from tensorfvm.vof_plic import disk_strip_moments


@pytest.mark.parametrize("axis", [0, 1])
def test_complementary_caps_recover_disk(axis):
    areas = torch.tensor([0., .04, .09], dtype=torch.float64)
    centres = torch.tensor([[0., 0.], [.3, .6], [.7, .25]], dtype=torch.float64)
    cap, moment = disk_strip_moments(areas, centres, .4, axis=axis)
    other, rest = disk_strip_moments(areas, centres, .6, axis=axis, positive=False)
    torch.testing.assert_close(cap + other, areas, atol=2e-15, rtol=0.)
    torch.testing.assert_close(moment + rest, areas[:, None]*(centres-.5), atol=2e-15, rtol=0.)


@pytest.mark.parametrize("area, centre, width", [(.3, (.05, .5), .25), (-.1, (.5, .5), .5),
                                                 (.1, (.5, .5), 1.1), (.1, (float("nan"), .5), .1)])
def test_rejects_infeasible_inputs(area, centre, width):
    with pytest.raises(ValueError):
        disk_strip_moments(area, centre, width)
