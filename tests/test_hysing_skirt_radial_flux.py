import numpy as np
import pytest
import torch

from scripts.verify_hysing_skirt_radial_flux import fold_areas, shell_fluxes


def test_reflected_columns_contribute_to_the_same_shell():
    columns = np.zeros(32)
    columns[[9, 22]] = (2., 3.)
    assert fold_areas(columns) == pytest.approx([0,0,0,5,0,0,0,0])


def test_radial_and_vertical_face_signs_in_reflected_halves():
    ledger = dict(gas_flux_x=torch.zeros(64,33), gas_flux_y=torch.zeros(65,32),
                  gas_compression=torch.zeros(64,32), gas_bounds_change=torch.zeros(64,32))
    # Both horizontal contributions move away from the axis at face radius 2/32.
    ledger['gas_flux_x'][18,14] = -2.
    ledger['gas_flux_x'][19,18] = 3.
    ledger['gas_flux_y'][18,16] = 7.
    ledger['gas_flux_y'][20,15] = 2.
    ledger['gas_compression'][19,16] = .75
    ledger['gas_bounds_change'][18,15] = -.25
    radial, vertical, source = shell_fluxes(ledger,18,20,16)
    assert radial == pytest.approx([0,5,0,0,0,0,0,0,0])
    assert vertical == pytest.approx([5,0,0,0,0,0,0,0])
    assert source == pytest.approx([.5,0,0,0,0,0,0,0])
