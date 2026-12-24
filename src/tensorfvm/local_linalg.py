"""Local dense operators; never densify global sparse systems."""
import torch


def apply_local_matrix(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Apply (batch, rows, cols) to (batch, cols, fields)."""
    return torch.bmm(matrix, rhs)


def face_increment(gradient: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    """Contract (faces, fields, dim) with (faces, dim)."""
    return apply_local_matrix(gradient, displacement.unsqueeze(-1)).squeeze(-1)


def least_squares_response(inverse: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Apply local inverse to (cells, fields, dim) RHS."""
    return apply_local_matrix(inverse, rhs.transpose(1, 2)).transpose(1, 2)


def solve_local_least_squares(design: torch.Tensor, differences: torch.Tensor) -> torch.Tensor:
    """Solve batched normal equations, returning zero for singular stencils.

    design: (batch, neighbors, dim); differences: (batch, neighbors, fields).
    """
    at = design.transpose(1, 2)
    normal = apply_local_matrix(at, design)
    rhs = apply_local_matrix(at, differences)
    _, info = torch.linalg.solve_ex(normal.detach(), rhs.detach())
    valid = info == 0
    eye = torch.eye(normal.shape[-1], dtype=normal.dtype, device=normal.device)
    safe = torch.where(valid[:, None, None], normal, eye)
    rhs = torch.where(valid[:, None, None], rhs, torch.zeros_like(rhs))
    return torch.linalg.solve(safe, rhs)


def fixed_stencil_response(design: torch.Tensor) -> torch.Tensor:
    """Precompute (A^T A)^-1 A^T for fixed geometry; singular stencils yield zero."""
    at = design.transpose(1, 2)
    normal = apply_local_matrix(at, design)
    response, info = torch.linalg.solve_ex(normal, at)
    return torch.where((info == 0)[:, None, None], response, torch.zeros_like(response))
