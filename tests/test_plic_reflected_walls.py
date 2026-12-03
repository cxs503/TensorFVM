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


@pytest.mark.parametrize("nx", [2, 8, 17])
@pytest.mark.parametrize("component", [0, 1])
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("advected", [False, True])
def test_material_symmetry_matches_reflected_full_tank(nx, component, relative, advected):
    from tensorfvm.material_momentum import phase_increment, symmetry_phase_increment

    rng = torch.Generator().manual_seed(104)
    def draw(shape):
        return torch.rand(shape, generator=rng, dtype=torch.float64)

    ny = 12
    old = .2 + .6 * draw((ny, nx))
    u, v = draw((ny, nx + 1)), draw((ny + 1, nx))
    # Shift the envelope to exercise the odd velocity bound beyond the halo.
    u[:, 1] += 3
    u[:, [0, -1]] = 0.
    v[[0, -1], :] = 0.
    gx, gy = .001 * u, .001 * v
    lx, ly = -.002 * u, -.002 * v
    new = old - gx.diff(dim=1) - gy.diff(dim=0)
    field = (v, u)[component]
    slip = draw((ny, nx-1) if component == 1 else (ny-1, nx)) if advected else None
    actual = symmetry_phase_increment(field, component, old, new, (gx, gy), (lx, ly), 1., 1000.,
                                      relative_momentum=relative, previous_slip=slip, return_slip=advected)
    full_old, full_u, full_v = reflect_hysing_half_fields(old, u, v)
    full_new, full_gx, full_gy = reflect_hysing_half_fields(new, gx, gy)
    _, full_lx, full_ly = reflect_hysing_half_fields(old, lx, ly)
    full_slip = None
    if advected:
        if component == 1:
            full_slip = torch.cat((slip, slip.new_zeros((ny, 1)), -slip.flip((1,))), dim=1)
        else:
            full_slip = torch.cat((slip, slip.flip((1,))), dim=1)
    oracle = phase_increment((full_v, full_u)[component], component, full_old, full_new,
                             (full_gx, full_gy), (full_lx, full_ly), 1., 1000.,
                             relative_momentum=relative, previous_slip=full_slip, return_slip=advected)
    if not advected:
        actual, oracle = (actual,), (oracle,)
    for a, b in zip(actual, oracle):
        torch.testing.assert_close(a, b[:, :nx - int(component == 1)], rtol=0., atol=1e-13)
