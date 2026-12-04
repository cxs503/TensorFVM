from math import hypot

import pytest
import torch

from tensorfvm.vof_plic import gas_interface_perimeter, reconstruct


def test_aligned_gas_block_counts_only_interior_boundary():
    alpha = torch.ones((4, 5), dtype=torch.float64)
    alpha[:2, 1:4] = 0.
    result = gas_interface_perimeter(alpha, *reconstruct(alpha), .2, .3)
    assert tuple(map(float, result)) == pytest.approx((0., 2*2*.3 + 3*.2))


def test_oblique_straight_cut_on_rectangular_cell():
    alpha = torch.tensor([[.5]], dtype=torch.float64)
    normal = torch.tensor([[[1., 1.]]], dtype=alpha.dtype)
    facets, mismatch = gas_interface_perimeter(alpha, normal, torch.ones_like(alpha), .2, .3)
    assert float(facets) == pytest.approx(hypot(.2, .3))
    assert float(mismatch) == 0.


def test_opposing_gas_intervals_only_overlap_in_the_middle():
    alpha = torch.full((1,2), .25, dtype=torch.float64)
    normal = torch.tensor([[[0., 1.], [0., -1.]]], dtype=alpha.dtype)
    cut = torch.tensor([[.25, -.75]], dtype=alpha.dtype)
    facets, mismatch = gas_interface_perimeter(alpha, normal, cut, .2, .3)
    assert float(facets) == pytest.approx(.4)
    assert float(mismatch) == pytest.approx(.15)


def test_plane_pinned_at_cell_face_has_no_internal_sliver():
    alpha = torch.tensor([[1.e-15]], dtype=torch.float64)
    perimeter = gas_interface_perimeter(alpha, *reconstruct(alpha), .25, .5)
    assert tuple(map(float, perimeter)) == (0., 0.)
