"""Check the local closed-wall Youngs stencil against a reflected periodic tank."""
import pytest
import torch

from tensorfvm.twophase_gap.hysing_standard import reflect_hysing_half_fields
from tensorfvm.vof_plic import advect_plic


@pytest.mark.parametrize("order", ["xy", "yx"])
def test_local_wall_reproduces_reflected_phase_and_flux(order):
    rng = torch.Generator().manual_seed(125)
    options = dict(generator=rng, dtype=torch.float64)
    phase = torch.rand((9, 7), **options)
    u = torch.rand((9, 8), **options) - .5
    v = torch.rand((10, 7), **options) - .5
    u[:, [0, -1]] = 0.
    v[[0, -1], :] = 0.
    full = reflect_hysing_half_fields(phase, u, v)
    local_flux, full_flux = {}, {}
    kwargs = dict(order=order, conservative_bounds=True, split_compression=True)
    local = advect_plic(phase, u, v, .1, 1., 1., reflect_x_walls=True,
                        flux_ledger=local_flux, **kwargs)
    mirrored = advect_plic(*full, .1, 1., 1., flux_ledger=full_flux, **kwargs)
    torch.testing.assert_close(local, mirrored[:, :7], rtol=0, atol=2e-14)
    for k in ('gas_flux_x', 'gas_flux_y', 'gas_compression', 'gas_bounds_change'):
        torch.testing.assert_close(local_flux[k], full_flux[k][:, :local_flux[k].shape[1]],
                                   rtol=0, atol=2e-14)


def test_reflected_wall_rejects_open_face():
    phase = torch.zeros(5, 4, dtype=torch.float64)
    u = phase.new_zeros(5, 5)
    u[:, -1] = .1
    with pytest.raises(ValueError, match='zero normal'):
        advect_plic(phase, u, phase.new_zeros(6, 4), .1, 1., 1., reflect_x_walls=True)
