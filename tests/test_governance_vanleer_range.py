"""Harmonic limiter scale robustness on finite, normal floating-point slopes."""
from decimal import Decimal, localcontext

import pytest
import torch
from tensorfvm.compressible.reconstruct import vanleer


@pytest.mark.parametrize("dtype,small,large", [
    (torch.float32, 1e-25, 1e25),
    (torch.float64, 1e-200, 1e200),
])
@pytest.mark.parametrize("sign", [1, -1])
def test_harmonic_range(dtype, small, large, sign):
    edge = torch.finfo(dtype).max * 0.9
    a = torch.tensor([small, small, large, large, small, large, edge], dtype=dtype)
    b = torch.tensor([small, 3*small, large, 2*large, large, small, edge], dtype=dtype)
    a = (sign*a).requires_grad_()
    b = (sign*b).requires_grad_()
    refs = []
    with localcontext() as ctx:
        ctx.prec = 80
        for x, y in zip(a.tolist(), b.tolist()):
            x, y = Decimal.from_float(x), Decimal.from_float(y)
            refs.append(tuple(float(v) for v in (2*x*y/(x+y), 2*(y/(x+y))**2, 2*(x/(x+y))**2)))
    expected = torch.tensor(refs, dtype=dtype).T
    out = vanleer(a, b)
    ga, gb = torch.autograd.grad(out.sum(), (a, b))
    tol = 2e-6 if dtype == torch.float32 else 2e-14
    for actual, ref in zip((out, ga, gb), expected):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref, rtol=tol, atol=0)
