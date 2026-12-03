"""Mode-two potential-flow inertia of a circular drop in a sealed square.

The outer fluid has zero normal velocity at the square and a prescribed unit
cos(2θ) or sin(2θ) radial velocity at a unit drop. The interior potential is
analytic. Radius and density scaling are restored in the period ratio.
"""
import argparse
import json
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def outer_inertia(nr, nt, wall_radius, boundary):
    if nr < 2 or nt < 16 or nt % 8 or wall_radius <= 1 or boundary not in ("circle", "square"):
        raise ValueError("require nr >= 2, nt divisible by eight and >= 16, and wall radius > 1")
    theta = np.arange(nt) * (2 * np.pi / nt)
    normal = np.column_stack((np.cos(theta), np.sin(theta)))
    outer = np.full(nt, wall_radius)
    if boundary == "square":
        outer /= np.max(np.abs(normal), axis=1)
    rings = np.linspace(0, 1, nr + 1)[:, None]
    radial = np.exp(rings * np.log(outer))
    xy = (radial[:, :, None] * normal).reshape(-1, 2)
    # Alternate diagonals so reflections about both modal axes preserve the mesh.
    j, i = np.indices((nr, nt))
    a = (j * nt + i).ravel()
    b = (j * nt + (i + 1) % nt).ravel()
    c, d = b + nt, a + nt
    flip = ((i + j).ravel() % 2).astype(bool)
    faces = np.concatenate([np.column_stack(t) for t in (
        (a[flip], b[flip], d[flip]), (b[flip], c[flip], d[flip]),
        (a[~flip], b[~flip], c[~flip]), (a[~flip], c[~flip], d[~flip]))])
    vertices = xy[faces]
    edges = np.roll(vertices, -1, axis=1) - np.roll(vertices, -2, axis=1)
    det = np.abs(edges[:, 0, 0]*edges[:, 1, 1] - edges[:, 0, 1]*edges[:, 1, 0])
    local = (edges @ edges.transpose(0, 2, 1)) / (2 * det[:, None, None])
    row = np.broadcast_to(faces[:, :, None], local.shape)
    col = np.broadcast_to(faces[:, None, :], local.shape)
    stiffness = coo_matrix((local.ravel(), (row.ravel(), col.ravel())),
                           shape=(len(xy), len(xy))).tocsc()
    # Integrate on the exact circular arc using linear angular traces. The hat
    # Fourier coefficient is Δθ sinc(mΔθ/2)^2 for either mode.
    step = 2 * math.pi / nt
    load = np.zeros((len(xy), 2))
    load[:nt] = -step * np.sinc(step / math.pi)**2 * np.column_stack((np.cos(2*theta), np.sin(2*theta)))
    if np.max(np.abs(np.sum(load, axis=0))) > 1e-12:
        raise ValueError("incompatible Neumann data")
    potential = splu(stiffness[1:, 1:]).solve(load[1:])
    return (load[1:].T @ potential) / (math.pi / 2)


def square_harmonics(wall_radius, count):
    """Fit the rigid outer wall with harmonic functions satisfying the inner flux."""
    mode = np.arange(2, 4 * count, 4)
    scale = (math.sqrt(2) * wall_radius)**mode
    def equations(y, parity):
        z = (wall_radius + 1j * y)[:, None]
        # Real positive/negative powers give cosines; opposite imaginary
        # signs give sines. Every correcting pair has zero radial derivative at r=1.
        deriv = mode * (z**(mode-1) - parity*z**(-mode-1)) / scale
        forcing = parity * z[:, 0]**-3
        part = np.real if parity == 1 else np.imag
        return part(deriv), part(forcing)
    sample = (np.arange(12 * count) + .5) * wall_radius / (12 * count)
    verify = np.linspace(0, wall_radius, 16 * count + 1)
    inertia, residual = [], []
    for parity in (1, -1):
        matrix, forcing = equations(sample, parity)
        coefficients = np.linalg.lstsq(matrix, -forcing, rcond=None)[0]
        check_matrix, check_forcing = equations(verify, parity)
        residual.append(float(np.max(np.abs(check_matrix @ coefficients + check_forcing))))
        inertia.append(float(1 - 4 * coefficients[0] / scale[0]))
    return dict(harmonic_pairs=count, outer_inertia_ratio=inertia,
                period_over_unbounded=np.sqrt((1 + np.asarray(inertia)) / 2).tolist(),
                max_wall_normal_speed=residual)


def measure(nr, nt, wall_radius):
    ratio = (wall_radius**4 + 1) / (wall_radius**4 - 1)
    result = {}
    for shape in ("circle", "square"):
        inertia = outer_inertia(nr, nt, wall_radius, shape)
        result[shape] = dict(outer_inertia_ratio=np.diag(inertia).tolist(),
                             cross_inertia_ratio=float(inertia[0, 1]),
                             period_over_unbounded=np.sqrt((1 + np.diag(inertia)) / 2).tolist())
    return dict(radial_layers=nr, angular_sectors=nt, box_diameters=wall_radius,
                circular_exact_outer_inertia_ratio=ratio, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--box-diameters", type=float, nargs="+", default=[4., 6.])
    a = p.parse_args()
    print(json.dumps([dict(box_diameters=w, meshes=[measure(n, 8*n, w) for n in a.layers],
                           harmonic_fits=[square_harmonics(w, k) for k in (3, 6, 12)]) for w in a.box_diameters],
                     indent=2, allow_nan=False))
