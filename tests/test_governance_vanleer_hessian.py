"""Independent representable Hessian check at subnormal slopes."""
from fractions import Fraction

import pytest
import torch
from tensorfvm.compressible.reconstruct import vanleer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("swap", [False, True])
def test_representable_subnormal_hessian(dtype, sign, ratio, swap):
    tiny = torch.finfo(dtype).tiny / 4
    x, y = sign * tiny, sign * tiny * ratio
    if swap:
        x, y = y, x
    a = torch.tensor(x, dtype=dtype, requires_grad=True)
    b = torch.tensor(y, dtype=dtype, requires_grad=True)
    ga, gb = torch.autograd.grad(vanleer(a, b), (a, b), create_graph=True)
    row_a = torch.autograd.grad(ga, (a, b), retain_graph=True)
    row_b = torch.autograd.grad(gb, (a, b))
    actual = torch.stack([torch.stack(row_a), torch.stack(row_b)])
    p, q = Fraction(a.item()), Fraction(b.item())
    denom = (p + q) ** 3
    expected = torch.tensor([[float(-4*q*q/denom), float(4*p*q/denom)],
                             [float(4*p*q/denom), float(-4*p*p/denom)]], dtype=dtype)
    assert torch.isfinite(expected).all()
    assert torch.isfinite(actual).all()
    tol = 2e-6 if dtype == torch.float32 else 2e-14
    torch.testing.assert_close(actual, expected, rtol=tol, atol=0)
