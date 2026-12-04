import pytest
import torch

from tensorfvm.vof_plic import fit_nested_band_moments


@pytest.mark.parametrize('axis', [0, 1])
def test_nested_axis_aligned_band(axis):
    # In unit parent coordinates the gas strip spans [0.15, 0.62].
    widths = torch.tensor([.4, 1., .48, 0.], dtype=torch.float64)
    field = widths.expand(3, 4) if axis == 0 else widths[:, None].expand(4, 3)
    direction = torch.zeros((1, 1, 2), dtype=field.dtype)
    direction[..., axis] = 1.
    area, moment, residual = fit_nested_band_moments(field, direction)
    assert area.item() == pytest.approx(.47)
    assert moment[..., axis].item() == pytest.approx(.47*(.385-.5))
    assert abs(moment[..., 1-axis].item()) < 1.e-14
    assert residual.item() < 1.e-14
    for left, right in zip((area, moment, residual), fit_nested_band_moments(field, -direction)):
        assert torch.equal(left, right)


def test_nested_band_fit_rejects_incompatible_mesh_and_zero_normal():
    field = torch.zeros(4, 6)
    with pytest.raises(ValueError, match="multiples"):
        fit_nested_band_moments(field, torch.ones(3, 2, 2))
    with pytest.raises(ValueError, match="nonzero"):
        fit_nested_band_moments(field, torch.zeros(2, 3, 2))
