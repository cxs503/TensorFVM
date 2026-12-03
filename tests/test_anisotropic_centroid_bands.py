import torch

from tensorfvm.vof_plic import (
    _centroid_band_fit,
    _centroid_transport_regions,
    cut_area,
    cut_centered_moments,
)


def test_covariance_contrast_of_isotropic_and_collinear_stencils():
    f = torch.ones((5, 5), dtype=torch.float64)
    m = f.new_zeros((5, 5, 2))
    backup = torch.ones_like(m)
    _, resolved, contrast = _centroid_band_fit(f, m, backup, periodic=False)
    assert not resolved[2, 2] and contrast[2, 2] < 1e-15
    f[[0, 1, 3, 4]] = 0
    for field in (f, f.T):
        _, resolved, contrast = _centroid_band_fit(field, m, backup, periodic=False)
        assert resolved[2, 2] and contrast[2, 2] == 1


def test_weighted_regions_reproduce_area_and_both_moments():
    rng = torch.Generator().manual_seed(473)
    f = torch.rand((7, 9), dtype=torch.float64, generator=rng)
    normal = torch.randn((*f.shape, 2), dtype=f.dtype, generator=rng)
    m = cut_centered_moments(f, normal) * 0.45
    for uniform in (False, True):
        regions = _centroid_transport_regions(f, m, uniform, anisotropic_bands=True)
        area = torch.zeros_like(f)
        moment = torch.zeros_like(m)
        for n, low, high, weight in regions:
            assert ((weight >= 0) & (weight <= 1)).all()
            lo = cut_area(*n.unbind(-1), low)
            hi = cut_area(*n.unbind(-1), high)
            area += weight * (hi - lo)
            moment += weight[..., None] * (cut_centered_moments(hi, n) - cut_centered_moments(lo, n))
        torch.testing.assert_close(area, f, rtol=0, atol=3e-14)
        torch.testing.assert_close(moment, m, rtol=0, atol=3e-14)
