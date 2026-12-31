"""Analytic oracle for van Leer under fullgraph CPU compilation."""
from fractions import Fraction

import pytest
import torch
from tensorfvm.compressible.reconstruct import vanleer


def oracle(a, b):
    values, da, db = [], [], []
    for x, y in zip(a.tolist(), b.tolist()):
        p, q = Fraction(x), Fraction(y)
        if p*q > 0:
            values.append(float(2*p*q/(p+q)))
            da.append(float(2*(q/(p+q))**2))
            db.append(float(2*(p/(p+q))**2))
        else:
            values.append(0.); da.append(0.); db.append(0.)
    return tuple(torch.tensor(v, dtype=a.dtype) for v in (values, da, db))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('backend', ['eager', 'aot_eager'])
@pytest.mark.parametrize('mode', ['forward', 'jvp', 'jacrev', 'backward', 'vmap'])
def test_fullgraph_vanleer(dtype, backend, mode):
    tiny = torch.finfo(dtype).tiny
    huge = torch.finfo(dtype).max
    s = torch.nextafter(torch.tensor(0., dtype=dtype), torch.tensor(1., dtype=dtype)).item()
    a = torch.tensor([s, 2*s, -s, -2*s, tiny/4, 1., -2., huge*.9, 0., 1., -1.], dtype=dtype)
    b = torch.tensor([2*s, s, -2*s, -s, tiny/2, 2., -1., huge*.8, 0., -1., 0.], dtype=dtype)
    value, da, db = oracle(a,b)
    tol = 3e-6 if dtype == torch.float32 else 2e-14
    if mode == 'forward':
        actual = torch.compile(vanleer, backend=backend, fullgraph=True)(a,b)
        expected, atol = value, s
    elif mode == 'jvp':
        def f(x,y):
            return torch.func.jvp(vanleer, (x,y), (torch.ones_like(x), -2*torch.ones_like(y)))[1]
        actual = torch.compile(f, backend=backend, fullgraph=True)(a,b)
        expected, atol = da-2*db, tol
    elif mode == 'jacrev':
        def f(x,y):
            return torch.func.jacrev(vanleer, argnums=(0,1))(x,y)
        actual = torch.stack(torch.compile(f, backend=backend, fullgraph=True)(a,b))
        expected, atol = torch.stack((da.diag(),db.diag())), tol
    elif mode == 'backward':
        x,y=a.requires_grad_(),b.requires_grad_()
        out = torch.compile(vanleer, backend=backend, fullgraph=True)(x,y)
        actual = torch.stack(torch.autograd.grad(out.sum(), (x,y)))
        expected, atol = torch.stack((da,db)), tol
    else:
        def f(x,y):
            return torch.vmap(vanleer)(x,y)
        actual = torch.compile(f, backend=backend, fullgraph=True)(a,b)
        expected, atol = value, s
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=tol, atol=atol)
