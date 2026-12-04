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


def test_filtered_square_perimeter_scales_and_matches_marching_squares():
    alpha = torch.ones((16, 18), dtype=torch.float64)
    alpha[4:11, 5:12] = 0
    near = shape(alpha, .1, trace_stages=True)["perimeter_stages"]
    far = shape(torch.roll(alpha, (1, -1), (0, 1)), 10., trace_stages=True)["perimeter_stages"]
    for stage, values in near.items():
        assert values["gas_loops"] == far[stage]["gas_loops"] == 1
        assert far[stage]["perimeter_m"] == pytest.approx(100 * values["perimeter_m"])
        assert far[stage]["area_m2"] == pytest.approx(10000 * values["area_m2"])
        assert far[stage]["circularity"] == pytest.approx(values["circularity"])
