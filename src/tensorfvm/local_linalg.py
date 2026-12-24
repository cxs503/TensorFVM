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
