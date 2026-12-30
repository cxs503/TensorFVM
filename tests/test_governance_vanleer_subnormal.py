from fractions import Fraction
import importlib
import os
import pytest
import torch

vanleer = importlib.import_module(os.getenv('VANLEER_MODULE', 'tensorfvm.compressible.reconstruct')).vanleer

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_subnormal_partials(dtype):
    tiny = float(torch.nextafter(torch.tensor(0., dtype=dtype), torch.tensor(1., dtype=dtype)))
    vals = [tiny, 2*tiny, 3*tiny, 4*tiny, 7*tiny, 31*tiny, torch.finfo(dtype).tiny]
    pairs = [(s*x, s*y) for x in vals for y in vals for s in (-1, 1)]
    a, b = torch.tensor(pairs, dtype=dtype).T.detach().requires_grad_()
    out = vanleer(a,b)
    da, db = torch.autograd.grad(out, (a,b), torch.ones_like(out))
    ref = [(2*Fraction(y)**2/(Fraction(x)+Fraction(y))**2, 2*Fraction(x)**2/(Fraction(x)+Fraction(y))**2) for x,y in pairs]
    ref = torch.tensor([[float(x), float(y)] for x,y in ref], dtype=dtype).T
    expected = torch.tensor([float(2*Fraction(x)*Fraction(y)/(Fraction(x)+Fraction(y))) for x,y in pairs],dtype=dtype)
    torch.testing.assert_close(out,expected,rtol=0,atol=0)
    assert torch.isfinite(out).all()
    assert torch.isfinite(da).all() and torch.isfinite(db).all()
    torch.testing.assert_close(da,ref[0],rtol=8*torch.finfo(dtype).eps,atol=0)
    torch.testing.assert_close(db,ref[1],rtol=8*torch.finfo(dtype).eps,atol=0)

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_transform_compatibility(dtype):
    a = torch.tensor([1.,2.,-3.],dtype=dtype,requires_grad=True)
    b = torch.tensor([2.,1.,-4.],dtype=dtype,requires_grad=True)
    out, j = torch.func.jvp(vanleer,(a,b),(torch.ones_like(a),torch.zeros_like(b)))
    da, = torch.autograd.grad(vanleer(a,b).sum(),a)
    torch.testing.assert_close(j,da)
    torch.testing.assert_close(torch.vmap(vanleer)(a,b),out)


def test_normal_second_derivative():
    a=torch.tensor([1.,2.,-3.],dtype=torch.float64,requires_grad=True)
    b=torch.tensor([2.,1.,-4.],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(vanleer,(a,b))
    assert torch.autograd.gradgradcheck(vanleer,(a,b))


def test_broadcast_backward():
    a=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    b=torch.tensor([2.,3.],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(vanleer,(a,b))
