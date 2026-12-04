"""Band inventory and counterflow have separate physical observables."""
import numpy as np
import torch

from scripts.verify_hysing_skirt_transfer_windows import band_sum, block_areas, block_fluxes, transport
from tensorfvm.vof_plic import advect_plic


def test_two_gas_blocks_cross_a_band_face_in_opposite_directions():
    # Two one-cell-high, two-cell-wide blocks start against opposite sides
    # of y=0.5 m. Each sweeps one quarter of a cell in its own column.
    h = 1./32
    dt = h/4
    alpha = torch.ones((64, 32), dtype=torch.float64)
    alpha[15, 5:7] = 0.
    alpha[16, 23:25] = 0.
    v = alpha.new_zeros((65, 32))
    v[1:-1, 4:8] = 1.
    v[1:-1, 22:26] = -1.
    u = alpha.new_zeros((64, 33))
    ledger = {}
    after = advect_plic(alpha, u, v, dt, h, h, conservative_bounds=True,
                        split_compression=True, flux_ledger=ledger)
    up, down, compression, bounds = transport(ledger, 2, h*h)
    expected = np.zeros(14)
    expected[8] = 2*h*dt
    np.testing.assert_allclose(up, expected, atol=1.e-15, rtol=0.)
    np.testing.assert_allclose(down, expected, atol=1.e-15, rtol=0.)
    difference = h*h*(band_sum(1-after, 2)-band_sum(1-alpha, 2))
    np.testing.assert_allclose(difference, -np.diff(up-down)+compression+bounds, atol=1.e-15)
    np.testing.assert_allclose(difference, 0., atol=1.e-15)


def test_two_gas_blocks_cross_different_column_faces():
    h = 1./32
    dt = h/4
    alpha = torch.ones((64, 32), dtype=torch.float64)
    alpha[8:10, 7] = 0.
    alpha[18:20, 24] = 0.
    u = alpha.new_zeros((64, 33))
    u[8:10, 1:-1] = 1.
    u[18:20, 1:-1] = -1.
    v = alpha.new_zeros((65, 32))
    ledger = {}
    after = advect_plic(alpha, u, v, dt, h, h, conservative_bounds=True,
                        split_compression=True, flux_ledger=ledger)
    flux = block_fluxes(ledger, 2, h*h)
    swept = 2*h*dt
    np.testing.assert_allclose(flux["right"], [0, swept, 0, 0, 0], atol=1.e-15)
    np.testing.assert_allclose(flux["left"], [0, 0, 0, swept, 0], atol=1.e-15)
    delta = block_areas(alpha-after, 2, h*h)
    np.testing.assert_allclose(delta, [-swept, swept, swept, -swept], atol=1.e-15)
