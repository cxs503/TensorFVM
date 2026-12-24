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
