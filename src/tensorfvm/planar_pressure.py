"""Conservative pressure fluxes through a fixed straight interface on a square-cell grid."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


@dataclass
class PlanarPressureResult:
    pressure: np.ndarray
    acceleration_x: np.ndarray
    acceleration_y: np.ndarray


def solve_planar_pressure(
    boundary_pressure, source, spacing, interface_point, normal, densities, *, order=1
):
    """Solve −div(grad(p)/ρ) = source, prescribing pressure at outer-ring cell centres.

    Cell (j,i) is centred at spacing*(i+.5,j+.5). The unit normal points from
    fluid 0 to fluid 1, and densities are given in that order. Return the cell
    pressure and the shared normal accelerations on interior x and y faces.
    On cuts the local fit enforces pressure and normal acceleration continuity.
    Order 1 reproduces affine transmission fields. Order 2 also fits quadratic
    fields wherever the stencil resolves both phase curvatures. The matrix can be nonsymmetric and uses a sparse direct solve.
    """
    if isinstance(order, bool) or order not in (1, 2):
        raise ValueError("transmission fit order must be 1 or 2")
    rim = np.asarray(boundary_pressure, dtype=float)
    rhs = np.asarray(source, dtype=float)
    origin = np.asarray(interface_point, dtype=float)
    direction = np.asarray(normal, dtype=float)
    rho = np.asarray(densities, dtype=float)
    if rim.ndim != 2 or min(rim.shape) < 3 or rhs.shape != rim.shape:
        raise ValueError(
            "pressure and source need matching two-dimensional grids of at least 3 by 3"
        )
    if (
        not np.isfinite(spacing)
        or spacing <= 0
        or rho.shape != (2,)
        or not np.all(np.isfinite(rho) & (rho > 0))
    ):
        raise ValueError("spacing and both densities must be positive and finite")
    if (
        origin.shape != (2,)
        or direction.shape != (2,)
        or not np.isfinite([origin, direction]).all()
    ):
        raise ValueError("interface point and normal must be finite 2D vectors")
    length = np.hypot(*direction)
    if length == 0 or not np.isfinite(length):
        raise ValueError("interface normal must have positive finite length")
    direction = direction / length
    tangent = np.array([-direction[1], direction[0]])
    ny, nx = rim.shape
    ids = np.arange(rim.size).reshape(rim.shape)
    interior = ids[1:-1, 1:-1].ravel()
    boundary = np.ones(rim.shape, dtype=bool)
    boundary[1:-1, 1:-1] = False
    if not np.all(np.isfinite(rim[boundary])) or not np.all(
        np.isfinite(rhs[~boundary])
    ):
        raise ValueError("boundary pressure and interior source must be finite")
    y, x = (np.indices(rim.shape) + 0.5) * spacing
    distance = (x - origin[0]) * direction[0] + (y - origin[1]) * direction[1]
    cell_rho = np.where(distance <= 0, rho[0], rho[1])

    def flux_matrix(axis):
        left = (ids[:, :-1] if axis == 0 else ids[:-1, :]).ravel()
        right = left + (1 if axis == 0 else nx)
        face_id = np.arange(len(left))
        mobility = 2 / (cell_rho.ravel()[left] + cell_rho.ravel()[right])
        grad = mobility / spacing
        rows, cols, values = [face_id, face_id], [left, right], [grad, -grad]
        dist = (distance.ravel()[left] + distance.ravel()[right]) / 2
        reaches = 0.5 * spacing * max(abs(direction))
        crossed = np.flatnonzero(abs(dist) <= reaches) if rho[0] != rho[1] else []
        for k in crossed:
            j, i = np.unravel_index(right[k], rim.shape)
            size = min(2 * order + 1, nx, ny)
            j0, i0 = (
                min(max(j - size // 2, 0), ny - size),
                min(max(i - size // 2, 0), nx - size),
            )
            patch = ids[j0 : j0 + size, i0 : i0 + size].ravel()
            # Work relative to the face centre to avoid a distant tangential origin.
            dx = x.ravel()[patch] - 0.5 * (x.ravel()[left[k]] + x.ravel()[right[k]])
            dy = y.ravel()[patch] - 0.5 * (y.ravel()[left[k]] + y.ravel()[right[k]])
            normal_column = cell_rho.ravel()[patch] * distance.ravel()[patch]
            basis = np.column_stack(
                (
                    np.ones(len(patch)),
                    (dx * tangent[0] + dy * tangent[1]) / spacing,
                    normal_column / (max(rho) * spacing),
                )
            )
            length_across = spacing * abs(direction[1 - axis])
            fraction = (
                np.clip(0.5 - dist[k] / length_across, 0.0, 1.0)
                if length_across
                else float(dist[k] <= 0.0)
            )
            parallel = fraction / rho[0] + (1 - fraction) / rho[1]
            exact = np.array(
                [
                    0.0,
                    -tangent[axis] * parallel / spacing,
                    -direction[axis] / (max(rho) * spacing),
                ]
            )
            li, ri = (
                np.flatnonzero(patch == left[k])[0],
                np.flatnonzero(patch == right[k])[0],
            )
            if order == 2:
                # Quadratic traces share their value and normal mobility at all
                # points on the plane. Normal curvature can differ by material.
                along = basis[:, 1]
                depth = distance.ravel()[patch] / spacing
                basis = np.column_stack(
                    (
                        basis,
                        along**2,
                        along * basis[:, 2],
                        np.minimum(depth, 0.0) ** 2,
                        np.maximum(depth, 0.0) ** 2,
                    )
                )
                across = direction[1 - axis]
                depth0 = dist[k] / spacing
                split = np.clip(-depth0 / across, -0.5, 0.5) if across else 0.0
                moment = np.zeros(4)
                for lo, hi in ((-0.5, split), (split, 0.5)):
                    mid = (lo + hi) / 2
                    d_mid = depth0 + mid * across
                    t_mid = mid * tangent[1 - axis]
                    phase = int(d_mid > 0.0)
                    moment[0] += (hi - lo) * 2 * t_mid * tangent[axis] / rho[phase]
                    moment[1] += (
                        (hi - lo)
                        * (t_mid * direction[axis] + d_mid * tangent[axis])
                        / max(rho)
                    )
                    moment[2 + phase] += (
                        (hi - lo) * 2 * d_mid * direction[axis] / rho[phase]
                    )
                exact = np.r_[exact, -moment / spacing]
            # Retain the two-point flux on the reconstruction residual.
            defect = exact - grad[k] * (basis[li] - basis[ri])
            # Scale pressure residuals by local density for the quadratic
            # reconstruction. A given pressure error has a much larger
            # acceleration effect in the light phase.
            scale = (
                min(rho) / cell_rho.ravel()[patch]
                if order == 2
                else np.ones(len(patch))
            )
            weights, _, rank, _ = np.linalg.lstsq(
                (scale[:, None] * basis).T, defect, rcond=None
            )
            weights *= scale
            if rank < basis.shape[1]:
                # A cut near a corner can have too few samples in one phase
                # to distinguish its separate normal curvature.
                weights, _, rank, _ = np.linalg.lstsq(
                    basis[:, :3].T, defect[:3], rcond=None
                )
                if rank != 3:
                    raise ValueError("cut-face pressure fit is rank deficient")
            weights[li] -= weights.sum()
            rows.append(np.full(len(patch), k))
            cols.append(patch)
            values.append(weights)
        flux = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(left), rim.size),
        ).tocsr()
        scatter = coo_matrix(
            (
                np.r_[np.ones(len(left)), -np.ones(len(left))] / spacing,
                (np.r_[left, right], np.r_[face_id, face_id]),
            ),
            shape=(rim.size, len(left)),
        ).tocsr()
        return flux, scatter

    fx, dx = flux_matrix(0)
    fy, dy = flux_matrix(1)
    operator = (dx @ fx + dy @ fy)[interior].tocsr()
    pressure = np.zeros(rim.size)
    # Assemble pressure differences around a prescribed datum before multiplying.
    datum = rim[0, 0]
    pressure[boundary.ravel()] = rim[boundary] - datum
    pressure[interior] = spsolve(
        operator[:, interior].tocsc(), rhs.ravel()[interior] - operator @ pressure
    )
    if not np.all(np.isfinite(pressure)):
        raise ArithmeticError("planar transmission pressure solve failed")
    return PlanarPressureResult(
        (pressure + datum).reshape(rim.shape),
        (fx @ pressure).reshape(ny, nx - 1),
        (fy @ pressure).reshape(ny - 1, nx),
    )
