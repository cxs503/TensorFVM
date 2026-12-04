import math

import pytest
import torch

from scripts.verify_hysing_terminal_area_basis import shape


def test_one_cell_diamond_and_change_of_length_unit():
    alpha = torch.ones((5, 5), dtype=torch.float64)
    alpha[2, 2] = 0
    for h in (0.125, 12.5):
        data = shape(alpha, h)
        assert data["fraction_area_m2"] == pytest.approx(h*h)
        assert data["enclosed_area_m2"] == pytest.approx(h*h/2)
        assert data["perimeter_m"] == pytest.approx(2*math.sqrt(2)*h)
        assert data["enclosed_circularity"] == pytest.approx(math.sqrt(math.pi)/2)
        assert data["fraction_circularity"] == pytest.approx(math.sqrt(math.pi/2))
