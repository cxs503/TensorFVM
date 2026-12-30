"""Independent van Leer limiter checks at inactive and active slopes."""
import pytest
import torch
from tensorfvm.compressible.reconstruct import vanleer, limited_slope


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inactive_slopes_finite_zero_gradient(dtype):
    a = torch.tensor([1., -2., 0., 3., 0., -4., 5.], dtype=dtype, requires_grad=True)
    b = torch.tensor([-1., 2., 0., 0., -7., 1., -3.], dtype=dtype, requires_grad=True)
    out = vanleer(a, b)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    ga, gb = torch.autograd.grad(out.sum(), (a, b))
    torch.testing.assert_close(ga, torch.zeros_like(ga), rtol=0, atol=0)
    torch.testing.assert_close(gb, torch.zeros_like(gb), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_active_slopes_against_independent_harmonic_mean(dtype):
    a = torch.tensor([1., 5., -2., -7., 3.], dtype=dtype, requires_grad=True)
    b = torch.tensor([3., 2., -4., -1., 3.], dtype=dtype, requires_grad=True)
    out = vanleer(a, b)
    # Independent reciprocal form and analytic partial derivatives.
    expected = 2 / (1 / a.detach() + 1 / b.detach())
    ga, gb = torch.autograd.grad(out.sum(), (a, b))
    tol = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(ga, 2*(b.detach()/(a.detach()+b.detach()))**2, rtol=tol, atol=tol)
    torch.testing.assert_close(gb, 2*(a.detach()/(a.detach()+b.detach()))**2, rtol=tol, atol=tol)


@pytest.mark.parametrize("axis", [0, 1])
def test_constant_padded_field_zero_gradient(axis):
    q = torch.full((7, 9), 2., dtype=torch.float64, requires_grad=True)
    slope = limited_slope(q, axis=axis, limiter="vanleer")
    (grad,) = torch.autograd.grad(slope.sum(), q)
    torch.testing.assert_close(slope, torch.zeros_like(q), rtol=0, atol=0)
    torch.testing.assert_close(grad, torch.zeros_like(q), rtol=0, atol=0)
