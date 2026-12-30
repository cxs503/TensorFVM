"""Exact rational reference for TVD limiters at finite floating-point extremes."""
from fractions import Fraction

import pytest
import torch

from tensorfvm.compressible.reconstruct import LIMITERS


def reference(name, a, b):
    a, b = Fraction(a), Fraction(b)
    if name == 'none':
        return (a + b) / 2
    if a * b <= 0:
        return Fraction(0)
    sign = 1 if a > 0 else -1
    a, b = abs(a), abs(b)
    if name == 'minmod':
        return sign * min(a, b)
    if name == 'mc':
        return sign * min(2 * a, 2 * b, (a + b) / 2)
    return sign * max(min(2 * a, b), min(a, 2 * b))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('name', ['minmod', 'superbee', 'mc', 'none'])
def test_finite_range(dtype, name):
    info = torch.finfo(dtype)
    sub = float(torch.nextafter(torch.tensor(0., dtype=dtype), torch.tensor(1., dtype=dtype)))
    vals = [0., sub, 2 * sub, info.tiny, info.tiny * 4, 1., info.max / 4, info.max * 0.75, info.max]
    pairs = [(a * s, b * t) for a in vals for b in vals for s in (-1, 1) for t in (-1, 1)]
    a, b = torch.tensor(pairs, dtype=dtype).T
    expected = torch.tensor([float(reference(name, x, y)) for x, y in zip(a.tolist(), b.tolist())], dtype=dtype)
    result = LIMITERS[name](a, b)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('name', ['mc', 'none'])
def test_high_range_gradient(dtype, name):
    maximum = torch.finfo(dtype).max
    a = torch.tensor([maximum * 0.75, -maximum * 0.75], dtype=dtype, requires_grad=True)
    b = torch.tensor([maximum, -maximum], dtype=dtype, requires_grad=True)
    out = LIMITERS[name](a, b)
    assert torch.isfinite(out).all()
    da, db = torch.autograd.grad(out, (a, b), torch.ones_like(out))
    torch.testing.assert_close(da, torch.full_like(a, 0.5), rtol=0, atol=0)
    torch.testing.assert_close(db, torch.full_like(b, 0.5), rtol=0, atol=0)
