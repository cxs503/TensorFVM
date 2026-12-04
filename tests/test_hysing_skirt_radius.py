import numpy as np
import pytest
import torch

from scripts.verify_hysing_skirt_radius import displacement, strip_areas


def test_reflection_preserves_radius_and_moves_gas_across_tank():
    gas = np.array([1., 0., 0., 0.])
    result = displacement(gas, gas[::-1], .25)
    assert result['horizontal_w1_m'] == pytest.approx(.75)
    assert result['radial_w1_m'] == 0.


def test_radial_motion_and_separate_normalization():
    gas = np.array([0., 2., 2., 0.])
    ref = np.array([1., 0., 0., 1.])
    result = displacement(gas, ref, .25)
    assert result['toward_wall_m'] == pytest.approx(.25)
    assert result['toward_center_m'] == 0.
    assert result['gas_m2'] == 2*result['reference_m2']


def test_straight_interface_integrates_to_known_strip_areas():
    h = 1/32
    alpha = torch.ones((64, 32), dtype=torch.float64)
    alpha[:, :8] = 0.
    alpha[:, 8] = .25
    gas = strip_areas(alpha, h, 4)
    expected = np.r_[np.ones(35), np.zeros(93)]*h/4/16
    assert gas == pytest.approx(expected)


def test_empty_reference_has_area_and_undefined_distance():
    result = displacement(np.ones(4), np.zeros(4), .25)
    assert result['reference_m2'] == 0.
    assert result['gas_m2'] == 4.
    assert result['radial_w1_m'] is None

def test_roundoff_area_is_reported_without_normalization():
    result = displacement(np.full(4, 1e-17), np.ones(4), .25)
    assert result['gas_m2'] == 4e-17
    assert result['horizontal_w1_m'] is None


def test_exact_radius_with_a_centreline_crossing_rectangle():
    from scripts.verify_hysing_reference_grid import polygon_cell_moments
    from scripts.verify_hysing_skirt_radius_moments import radius_in_band

    h = 1/32
    # Neither side length is a multiple of the cell spacing.
    left, right = .081, .137
    rectangle = np.array([[.5-left, .55], [.5+right, .55],
                          [.5+right, .64], [.5-left, .64], [.5-left, .55]])
    gas, moments = polygon_cell_moments([rectangle], 32, 64, h, h)
    area, radius = radius_in_band(gas, moments, h)
    assert area == pytest.approx((left+right)/16, abs=1e-14)
    assert radius == pytest.approx((left**2+right**2)/(2*(left+right)), abs=1e-14)
