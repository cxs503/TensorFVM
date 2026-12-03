import math

import pytest
import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry


def test_square_rings_use_signed_areas_and_every_boundary():
    # The 0.5 contour is exactly half a cell away from each occupied cell centre;
    # marching squares cuts a right triangle of area 1/8 from each of four corners.
    alpha = torch.ones((17, 21), dtype=torch.float64)
    alpha[2:12, 2:12] = 0
    alpha[5:9, 5:9] = 1
    alpha[4:6, 15:17] = 0
    geom = interface_geometry(alpha, 1., 1., enclosed_shape=True)
    area = (100-.5) - (16-.5) + (4-.5)
    perimeter = sum(4*(side-1)+2*math.sqrt(2) for side in (10, 4, 2))
    assert geom["enclosed_area_m2"] == pytest.approx(area)
    assert geom["enclosed_circularity"] == pytest.approx(2*math.sqrt(math.pi*area)/perimeter)
    assert len(geom["gas_loop_areas_m2"]) == 2
    assert len(geom["liquid_loop_areas_m2"]) == 1
    assert geom["gas_area_m2"] == 88.
    assert "enclosed_area_m2" not in interface_geometry(alpha, 1., 1.)


@pytest.mark.parametrize("inverted", [False, True])
def test_wall_connected_gas_has_no_enclosed_shape(inverted):
    alpha = torch.ones((8, 9), dtype=torch.float64)
    alpha[2:6, 2:6] = 0
    if inverted:
        alpha = 1.-alpha  # Closed liquid island surrounded by gas at the wall.
    else:
        alpha[3, :3] = 0  # Open contours where the bubble meets the wall.
    geom = interface_geometry(alpha, .25, .125, enclosed_shape=True)
    assert geom["enclosed_area_m2"] is None
    assert geom["enclosed_circularity"] is None
