import numpy as np
import pytest
import torch
from scipy import sparse

from tensorfvm.sparse_linalg import csr_from_scipy, sparse_apply


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("fields", [1, 4])
def test_sparse_apply(dtype, device, fields):
    a = sparse.coo_matrix(([2., -1., 3., 4., 1.], ([0, 0, 1, 2, 2], [0, 1, 2, 0, 0])), shape=(4, 3))
    x = np.arange(3*fields, dtype=float).reshape(3, fields) + .25
    matrix = csr_from_scipy(a, device=device, dtype=dtype)
    rhs = torch.as_tensor(x, dtype=dtype, device=device)
    expected = torch.as_tensor(a @ x, dtype=dtype, device=device)
    torch.testing.assert_close(sparse_apply(matrix, rhs), expected)
    torch.testing.assert_close(sparse_apply(matrix, rhs[:, 0]), expected[:, 0])
    assert matrix.layout == torch.sparse_csr


def test_batched_gmres():
    from tensorfvm.sparse_linalg import batched_gmres
    a = sparse.diags([-1., 4., .5], [-1, 0, 1], shape=(12, 12), format="csr")
    matrix = csr_from_scipy(a, device="cpu", dtype=torch.float64)
    b = torch.randn(12, 4, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    b[:, 1] = 0
    b[:, 2] = b[:, 0]
    x, residual = batched_gmres(matrix, b, restart=8, rtol=1e-10)
    expected = torch.from_numpy(sparse.linalg.spsolve(a, b.numpy()))
    torch.testing.assert_close(x, expected, atol=1e-9, rtol=1e-9)
    assert torch.all(residual <= torch.maximum(b.norm(dim=0)*1e-10, b.new_full((4,), 1e-12)))
    with pytest.raises(RuntimeError):
        batched_gmres(matrix, b, restart=1, max_cycles=1, rtol=1e-14, atol=0)


@pytest.mark.parametrize("dependent", [False, True])
def test_block_gmres(dependent):
    from tensorfvm.sparse_linalg import block_gmres
    a = sparse.diags([-1., 4., .5], [-1, 0, 1], shape=(16, 16), format="csr")
    matrix = csr_from_scipy(a, device="cpu", dtype=torch.float64)
    b = torch.randn(16, 4, generator=torch.Generator().manual_seed(51), dtype=torch.float64)
    if dependent:
        b[:, 1] = 0
        b[:, 2] = 2*b[:, 0]
    x, residual = block_gmres(matrix, b, restart=5, rtol=1e-10,
                              preconditioner=lambda r: r/4)
    expected = torch.from_numpy(sparse.linalg.spsolve(a, b.numpy()))
    torch.testing.assert_close(x, expected, atol=1e-9, rtol=1e-9)
    assert torch.all(residual <= torch.maximum(b.norm(dim=0)*1e-10, b.new_full((4,), 1e-12)))
    with pytest.raises(RuntimeError):
        block_gmres(matrix, b, restart=1, max_cycles=1, rtol=1e-14, atol=0)
