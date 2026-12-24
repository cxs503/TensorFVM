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


@torch.no_grad()
def batched_gmres(matrix, rhs, *, initial=None, restart=20, max_cycles=50,
                  rtol=1e-9, atol=1e-12, preconditioner=None):
    """Independent Krylov spaces with shared SpMM, not mathematical block GMRES.

    Returns solution and per-column true residual. Raises on nonconvergence.
    """
    if rhs.ndim != 2 or matrix.shape != (rhs.shape[0], rhs.shape[0]):
        raise ValueError("Expected square CSR and (rows, fields) RHS")
    if restart < 1 or max_cycles < 1 or rtol < 0 or atol < 0:
        raise ValueError("Invalid solver controls")
    pre = preconditioner if preconditioner is not None else lambda x: x
    x = torch.zeros_like(rhs) if initial is None else initial.clone()
    target = torch.maximum(rhs.norm(dim=0)*rtol, rhs.new_full((rhs.shape[1],), atol))
    tiny = torch.finfo(rhs.dtype).tiny
    for _ in range(max_cycles):
        residual = rhs - sparse_apply(matrix, x)
        active = residual.norm(dim=0) > target
        if not bool(active.any()):
            break
        r = pre(residual)
        beta = r.norm(dim=0)
        v = [torch.where(active[None, :], r / beta.clamp_min(tiny), 0.)]
        h = rhs.new_zeros((rhs.shape[1], restart+1, restart))
        base = x.clone()
        for j in range(restart):
            w = pre(sparse_apply(matrix, v[j]))
            for _pass in range(2):
                for i in range(j+1):
                    coeff = (v[i]*w).sum(dim=0)
                    h[:, i, j] += coeff
                    w = w - v[i]*coeff
            norm = w.norm(dim=0)
            h[:, j+1, j] = norm
            e = rhs.new_zeros((rhs.shape[1], j+2, 1))
            e[:, 0, 0] = beta
            # Pseudoinverse handles converged and rank-deficient Krylov columns.
            y = (torch.linalg.pinv(h[:, :j+2, :j+1]) @ e).squeeze(-1)
            candidate = base + (torch.stack(v, dim=-1)*y[None, :, :]).sum(-1)
            x = torch.where(active[None, :], candidate, x)
            if bool(((rhs-sparse_apply(matrix,x)).norm(dim=0) <= target).all()):
                break
            v.append(w / norm.clamp_min(tiny))
    residual = (rhs - sparse_apply(matrix, x)).norm(dim=0)
    if not bool(torch.isfinite(x).all() and (residual <= target).all()):
        raise RuntimeError("Batched GMRES failed true residual gate")
    return x, residual


@torch.no_grad()
def block_gmres(matrix, rhs, *, initial=None, restart=10, max_cycles=50,
                rtol=1e-9, atol=1e-12, preconditioner=None):
    """Restarted block GMRES with rank-adaptive orthogonal block expansion.

    Minimize the left-preconditioned residual over a shared block Krylov
    space; acceptance always uses each column's unpreconditioned residual.
    """
    if rhs.ndim != 2 or matrix.shape != (rhs.shape[0], rhs.shape[0]):
        raise ValueError("Expected square CSR and matrix RHS")
    if restart < 1 or max_cycles < 1 or rtol < 0 or atol < 0:
        raise ValueError("Invalid solver controls")
    pre = preconditioner if preconditioner is not None else lambda x: x
    x = torch.zeros_like(rhs) if initial is None else initial.clone()
    target = torch.maximum(rhs.norm(dim=0)*rtol, rhs.new_full((rhs.shape[1],), atol))
    eps = torch.finfo(rhs.dtype).eps

    def orthogonal_block(w, scale):
        u, s, _ = torch.linalg.svd(w, full_matrices=False)
        keep = s > eps * max(w.shape) * scale
        return u[:, keep]

    for _ in range(max_cycles):
        residual = rhs - sparse_apply(matrix, x)
        if bool((residual.norm(dim=0) <= target).all()):
            break
        r = pre(residual)
        q = orthogonal_block(r, r.norm())
        basis = []
        qav = rhs.new_zeros((rhs.shape[0], 0))
        rav = rhs.new_zeros((0, 0))
        base = x.clone()
        for _step in range(restart):
            if q.shape[1] == 0:
                break
            basis.append(q)
            aq = pre(sparse_apply(matrix, q))
            v = torch.cat(basis, dim=1)
            # Incremental rank-revealing factorization of the operator images.
            coeff = qav.T @ aq
            remainder = aq - qav @ coeff
            correction = qav.T @ remainder
            coeff = coeff + correction
            remainder = remainder - qav @ correction
            new_q = orthogonal_block(remainder, aq.norm())
            new_r = new_q.T @ remainder
            top = torch.cat((rav, coeff), dim=1)
            bottom = torch.cat((rhs.new_zeros((new_q.shape[1], rav.shape[1])), new_r), dim=1)
            rav = torch.cat((top, bottom), dim=0)
            qav = torch.cat((qav, new_q), dim=1)
            x = base + v @ (torch.linalg.pinv(rav) @ (qav.T @ r))
            if bool(((rhs-sparse_apply(matrix,x)).norm(dim=0) <= target).all()):
                break
            w = aq
            for _pass in range(2):
                w = w - v @ (v.T @ w)
            q = orthogonal_block(w, aq.norm())
    residual = (rhs-sparse_apply(matrix,x)).norm(dim=0)
    if not bool(torch.isfinite(x).all() and (residual <= target).all()):
        raise RuntimeError("Block GMRES failed true residual gate")
    return x, residual
