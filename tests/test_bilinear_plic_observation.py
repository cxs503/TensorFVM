import numpy as np
import pytest
import torch

from scripts.verify_hysing_reference_grid import polygon_cell_moments
from scripts.verify_plic_parallel_band import clip
from tensorfvm.vof_plic import cut_centered_moments


def test_half_plane_and_native_polygon_against_triangle_integrals():
    rng = np.random.default_rng(639)
    square = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
    for angle in [0., np.pi/2, *rng.uniform(-np.pi, np.pi, 45)]:
        normal = np.array([np.cos(angle), np.sin(angle)])
        polygon = clip(square, normal, .5*normal.sum() + rng.uniform(-.46,.46))
        centred = np.asarray(polygon)-.5
        area, expected_xy = 0., 0.
        for a, b in zip(centred[1:-1], centred[2:]):
            u, v = a-centred[0], b-centred[0]
            weight = abs(u[0]*v[1] - u[1]*v[0])/2.
            x, y = np.array([centred[0], a, b]).T
            area += weight
            expected_xy += weight*(x.sum()*y.sum()+x@y)/12.
        first, xy = cut_centered_moments(torch.tensor(area, dtype=torch.float64),
                                         torch.from_numpy(normal), include_xy=True)
        assert xy.item() == pytest.approx(expected_xy, abs=2e-15)
        f, m, cross = polygon_cell_moments([polygon], 1, 1, 1., 1., include_xy=True)
        assert f.item() == pytest.approx(area, abs=2e-14)
        torch.testing.assert_close(m[0,0], first, rtol=0, atol=1e-14)
        assert cross.item() == pytest.approx(expected_xy, abs=2e-15)
