import pytest
import torch

from tensorfvm.local_linalg import face_increment, least_squares_response


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_local_operators(dim, dtype, device):
    gen = torch.Generator(device=device).manual_seed(42)
    a = torch.randn(17, dim, dim, generator=gen, dtype=dtype, device=device)
    b = torch.randn(17, 5, dim, generator=gen, dtype=dtype, device=device)
    d = torch.randn(17, dim, generator=gen, dtype=dtype, device=device)
    torch.testing.assert_close(face_increment(b, d), (b * d[:, None, :]).sum(-1))
    torch.testing.assert_close(least_squares_response(a, b), torch.einsum("nij,ncj->nci", a, b))


@pytest.mark.parametrize("op", [face_increment, least_squares_response])
def test_local_gradcheck(op):
    a = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
    shape = (3, 2) if op is face_increment else (3, 4, 2)
    b = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(op, (a, b))
