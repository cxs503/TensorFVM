"""Exact scalar oracle for compiled broadcast and strided van Leer inputs."""
from fractions import Fraction

import pytest
import torch
from tensorfvm.compressible.reconstruct import vanleer


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('backend', ['eager', 'aot_eager'])
def test_compiled_broadcast_strided(dtype, backend):
    s = torch.nextafter(torch.tensor(0., dtype=dtype), torch.tensor(1., dtype=dtype)).item()
    a = torch.tensor([[s, 0., 1., 0., -2., 0.]], dtype=dtype)[:, ::2].T
    b = torch.tensor([[2*s, 0., 2., 0., -1., 0.]], dtype=dtype)[:, ::2]
    assert not a.is_contiguous() and not b.is_contiguous()
    value, da, db = [], [], []
    for x in a.flatten().tolist():
        for y in b.flatten().tolist():
            p, q = Fraction(x), Fraction(y)
            if p*q > 0:
                value.append(float(2*p*q/(p+q)))
                da.append(float(2*(q/(p+q))**2))
                db.append(float(2*(p/(p+q))**2))
            else:
                value.append(0.); da.append(0.); db.append(0.)
    v, dx, dy = (torch.tensor(z, dtype=dtype).reshape(3,3) for z in (value,da,db))
    tol = 3e-6 if dtype == torch.float32 else 2e-14
    x, y = a.requires_grad_(), b.requires_grad_()
    out = torch.compile(vanleer, backend=backend, fullgraph=True)(x,y)
    # Absolute subnormal tolerance alone can hide an erroneous zero.
    assert torch.equal(out == 0, v == 0)
    torch.testing.assert_close(out, v, rtol=tol, atol=s)
    gx, gy = torch.autograd.grad(out.sum(), (x,y))
    torch.testing.assert_close(gx, dx.sum(1, keepdim=True), rtol=tol, atol=tol)
    torch.testing.assert_close(gy, dy.sum(0, keepdim=True), rtol=tol, atol=tol)
    def directional(x,y):
        return torch.func.jvp(vanleer, (x,y), (torch.ones_like(x), -2*torch.ones_like(y)))[1]
    tangent = torch.compile(directional, backend=backend, fullgraph=True)(a,b)
    torch.testing.assert_close(tangent, dx-2*dy, rtol=tol, atol=tol)
