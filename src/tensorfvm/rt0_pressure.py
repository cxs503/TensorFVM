"""Sealed Cartesian RT0 projection with kinetic energy integrated over PLIC phases."""

from functools import lru_cache

import numpy as np
from scipy.sparse import block_diag, coo_matrix
from scipy.sparse.linalg import spsolve
import torch

from .planar_pressure import PlanarProjectionResult
from .vof_plic import cut_centered_moments, reconstruct


@lru_cache(maxsize=4)
def _vertex_curl(ny, nx):
    # Differences of a streamfunction on interior vertices give every
    # solenoidal free-face field in a simply connected sealed rectangle.
    j, i = np.indices((ny - 1, nx - 1))
    n_u = ny * (nx - 1)
    bottom = j * (nx - 1) + i
    left = n_u + j * nx + i
    rows = np.concatenate([r.ravel() for r in (bottom, bottom + nx - 1, left, left + 1)])
    return coo_matrix((np.repeat([1., -1., -1., 1.], i.size),
                       (rows, np.tile(np.arange(i.size), 4))),
                      shape=(n_u + (ny - 1) * nx, i.size)).tocsr()


def _component_mass(average, first, second):
    # Assemble along the last array axis. The two RT0 basis functions in
    # each cell are 1/2 - xi and 1/2 + xi in centred unit coordinates.
    low = average / 4. - first + second
    high = average / 4. + first + second
    cross = average / 4. - second
    diagonal = high[:, :-1] + low[:, 1:]
    ids = np.arange(diagonal.size).reshape(diagonal.shape)
    left, right = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    interior_cross = cross[:, 1:-1].ravel()
    matrix = coo_matrix((np.r_[diagonal.ravel(), interior_cross, interior_cross],
                         (np.r_[ids.ravel(), left, right], np.r_[ids.ravel(), right, left])),
                        shape=(ids.size, ids.size)).tocsr()
    # A uniform body force also loads free basis functions in wall cells.
    load = (average / 2. + first)[:, :-1] + (average / 2. - first)[:, 1:]
    return matrix, load


def project_rt0_velocity(u, v, dt, spacing, liquid_fraction, densities, *, body_acceleration=(0., 0.)):
    """Project MAC velocities in the consistent RT0 kinetic energy on a square-cell grid.

    Supply zero outer normal velocity, liquid volume fractions and (gas, liquid)
    densities. A uniform body acceleration is optional and is integrated over
    the two phases, including the basis support next to the walls. The
    pressure has zero cell mean. All input arrays are retained by the caller.
    """
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    alpha = torch.as_tensor(liquid_fraction, dtype=torch.float64, device="cpu").detach()
    if alpha.ndim != 2 or min(alpha.shape) < 2:
        raise ValueError("the liquid fraction grid must be at least 2 by 2")
    ny, nx = alpha.shape
    if u.shape != (ny, nx + 1) or v.shape != (ny + 1, nx):
        raise ValueError("face velocities must match the liquid fraction grid")
    if not np.isfinite(u).all() or not np.isfinite(v).all() or u[:, [0, -1]].any() or v[[0, -1]].any():
        raise ValueError("finite MAC velocities with zero normal wall values are required")
    rho = np.asarray(densities, dtype=float)
    force = np.asarray(body_acceleration, dtype=float)
    if rho.shape != (2,) or not np.all(np.isfinite(rho) & (rho > 0.)):
        raise ValueError("both phase densities must be positive and finite")
    if force.shape != (2,) or not np.isfinite(force).all():
        raise ValueError("body acceleration must have two finite components")
    if not np.isfinite([dt, spacing]).all() or min(dt, spacing) <= 0.:
        raise ValueError("time step and spacing must be positive and finite")

    normal, _ = reconstruct(alpha, method="elvira")
    first, second = cut_centered_moments(alpha, normal, include_second=True)
    gas, liquid = rho / rho.max()
    contrast = liquid - gas
    average = gas * (1. - alpha.numpy()) + liquid * alpha.numpy()
    first = contrast * first.numpy()
    second = gas / 12. + contrast * second.numpy()
    mx, fx = _component_mass(average, first[..., 0], second[..., 0])
    my, fy = _component_mass(average.T, first[..., 1].T, second[..., 2].T)
    # y was assembled column by column. Map to the usual row-major MAC layout.
    y_order = np.arange(fy.size).reshape(fy.shape).T.ravel()
    mass = block_diag((mx, my[y_order][:, y_order]), format="csr")
    faces = np.r_[u[:, 1:-1].ravel(), v[1:-1].ravel()]
    momentum = mass @ faces + dt * np.r_[force[0] * fx.ravel(), force[1] * fy.T.ravel()]
    curl = _vertex_curl(ny, nx)
    mass_curl = mass @ curl
    potential = spsolve((curl.T @ mass_curl).tocsc(), curl.T @ momentum)
    corrected = curl @ potential
    u_new, v_new = np.zeros_like(u), np.zeros_like(v)
    u_new[:, 1:-1] = corrected[:fx.size].reshape(fx.shape)
    v_new[1:-1] = corrected[fx.size:].reshape(ny - 1, nx)

    # The RT0 residual annihilates every discrete curl, hence it is a
    # gradient. Integrate pressure jumps first up the wall and then along rows.
    jump = (momentum - mass @ corrected) * (rho.max() * spacing / dt)
    x_jump = jump[:fx.size].reshape(fx.shape)
    y_jump = jump[fx.size:].reshape(ny - 1, nx)
    pressure = np.zeros((ny, nx))
    pressure[1:, 0] = np.cumsum(y_jump[:, 0])
    pressure[:, 1:] = pressure[:, :1] + np.cumsum(x_jump, axis=1)
    return PlanarProjectionResult(u_new, v_new, pressure - pressure.mean())
