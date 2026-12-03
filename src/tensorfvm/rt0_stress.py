"""Cartesian MAC symmetric-gradient stiffness for the consistent RT0 mass solve."""

from functools import lru_cache

import numpy as np
from scipy.sparse import block_diag, diags, eye, hstack, kron

from .two_phase_vof import mixture_viscosity


@lru_cache(maxsize=4)
def _strain_matrices(ny, nx):
    # A row of the forward difference of cell-centre tangential velocities
    # contributes to vertex shear. Its negative transpose is the divergence
    # of free face velocities into cells with zero outer normal velocity.
    def forward(n):
        return diags((-np.ones(n - 1), np.ones(n - 1)), (0, 1), shape=(n - 1, n))

    gx, gy = forward(nx), forward(ny)
    du = kron(eye(ny), -gx.T, format="csr")
    dv = kron(-gy.T, eye(nx), format="csr")
    shear = hstack((kron(gy, eye(nx-1)), kron(eye(ny-1), gx)), format="csr")
    return du, dv, shear


def viscous_stiffness(alpha, viscosities, spacing, no_slip_lids):
    """Positive stress stiffness with zero side traction and prescribed lid slip."""
    mu = mixture_viscosity(alpha, viscosities[1], viscosities[0]).numpy()
    ny, nx = mu.shape
    du, dv, shear = _strain_matrices(ny, nx)
    weight = diags(2. * mu.ravel())
    stiffness = block_diag((du.T @ weight @ du, dv.T @ weight @ dv), format="csr")
    quadrants = np.stack((mu[:-1, :-1], mu[1:, :-1], mu[:-1, 1:], mu[1:, 1:]))
    least = quadrants.min(axis=0)
    relative = least / np.where(quadrants > 0., quadrants, 1.)
    vertex = 4. * least / np.maximum(relative.sum(axis=0), 1.)
    stiffness += shear.T @ diags(vertex.ravel()) @ shear
    if no_slip_lids:
        wall = np.zeros((ny, nx-1))
        # Twice the mean viscosity enforces zero tangential speed half a cell
        # away. Only horizontal velocities touch the horizontal lids.
        wall[[0, -1]] = mu[[0, -1], :-1] + mu[[0, -1], 1:]
        stiffness += diags(np.r_[wall.ravel(), np.zeros((ny-1)*nx)])
    return stiffness / spacing**2
