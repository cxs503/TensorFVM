"""Shared sparse operators for finite-volume linear systems."""
import torch


def csr_from_scipy(matrix, *, device, dtype):
    """Convert host sparse matrix without densifying or mutating caller."""
    matrix = matrix.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device=device),
        torch.as_tensor(matrix.indices, device=device),
        torch.as_tensor(matrix.data, device=device, dtype=dtype),
        size=matrix.shape, check_invariants=True)


def sparse_apply(matrix, rhs):
    """Apply CSR matrix to a vector or a matrix of independent RHS columns."""
    if matrix.layout != torch.sparse_csr:
        raise ValueError("Expected CSR matrix")
    if rhs.ndim == 1:
        return torch.sparse.mm(matrix, rhs[:, None])[:, 0]
    if rhs.ndim == 2:
        return torch.sparse.mm(matrix, rhs)
    raise ValueError("Expected vector or matrix RHS")
