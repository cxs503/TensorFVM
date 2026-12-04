import pytest
import torch

from scripts.verify_hysing_isolated_flux import centred_disk_flux
from tensorfvm.vof_plic import advect_plic


def translate(alpha, velocity, *, disk, direct=False):
    rows, cols = alpha.shape
    ledger = {}
    u = alpha.new_full((rows, cols + 1), velocity)
    v = alpha.new_zeros((rows + 1, cols))
    result = advect_plic(alpha, u, v, 1., 1., 1., flux_ledger=ledger,
                         reconstruction="lvira_l1", isolated_disk_flux=disk,
                         conservative_bounds=True, split_compression=True,
                         direct_phase_flux=direct)
    return result, ledger["gas_flux_x"]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("speed", [-.51, .49, .5, 1.])
def test_phase_exchange_matches_analytic_segment(direct, speed):
    gas = torch.ones((7, 9), dtype=torch.float64)
    gas[3, 4] = .8
    gas_update, gas_flux = translate(gas, speed, disk=True, direct=direct)
    liquid_update, ambient_flux = translate(1 - gas, speed, disk=True, direct=direct)
    face = 4 + int(speed > 0)
    expected = centred_disk_flux(.2, abs(speed))
    assert abs(gas_flux[3, face].item()) == pytest.approx(expected, abs=1e-14)
    torch.testing.assert_close(gas_update, 1-liquid_update, atol=1e-14, rtol=0.)
    torch.testing.assert_close(gas_flux + ambient_flux, torch.full_like(gas_flux, speed),
                               atol=1e-14, rtol=0.)
    assert abs(float((1-gas_update).sum()) - .2) < 1e-14


@pytest.mark.parametrize("kind", ["adjacent", "boundary", "too_large"])
def test_ineligible_cells_keep_planar_flux(kind):
    alpha = torch.ones((7, 9), dtype=torch.float64)
    if kind == "adjacent":
        alpha[3, 3:5] = .8
    elif kind == "boundary":
        alpha[0, 4] = .8
    else:
        alpha[3, 4] = .05
    _, planar = translate(alpha, .49, disk=False)
    _, experimental = translate(alpha, .49, disk=True)
    assert torch.equal(experimental, planar)
