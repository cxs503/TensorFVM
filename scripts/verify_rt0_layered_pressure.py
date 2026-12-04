"""Compare the PLIC RT0 projection with direct phase quadrature and a mixed pressure solve."""
import argparse
import json
from pathlib import Path

import numpy as np

from tensorfvm.rt0_pressure import project_rt0_velocity


def independent_layer(u, v, h, dt, interface, densities, force, *, extra_load=None):
    ny, nx = u.shape[0], v.shape[1]
    ix, iy = np.full(u.shape, -1), np.full(v.shape, -1)
    nu = ny * (nx - 1)
    ix[:, 1:-1] = np.arange(nu).reshape(ny, nx - 1)
    iy[1:-1] = nu + np.arange((ny - 1) * nx).reshape(ny - 1, nx)
    nf = nu + (ny - 1) * nx
    mass, divergence, load = np.zeros((nf, nf)), np.zeros((nx * ny, nf)), np.zeros(nf)
    nodes, weights = np.polynomial.legendre.leggauss(2)
    for j, i in np.ndindex(ny, nx):
        faces = np.array([ix[j, i], ix[j, i + 1], iy[j, i], iy[j + 1, i]])
        active = faces >= 0
        ids = faces[active]
        divergence[j * nx + i, ids] = np.array([-1., 1., -1., 1.])[active]
        cut = np.clip(interface / h - j, 0., 1.)
        for low, high, rho in ((0., cut, densities[0]), (cut, 1., densities[1])):
            for xn, wx in zip(nodes, weights):
                x = (1. + xn) / 2.
                for yn, wy in zip(nodes, weights):
                    y = low + (1. + yn) * (high - low) / 2.
                    basis = np.array([[1.-x, x, 0., 0.], [0., 0., 1.-y, y]])[:, active]
                    weight = rho * wx * wy * (high - low) / 4.
                    mass[np.ix_(ids, ids)] += weight * basis.T @ basis
                    load[ids] += weight * (basis.T @ force)
    w = np.r_[u[:, 1:-1].ravel(), v[1:-1].ravel()]
    # Physical pressure impulse q = dt p / h; bottom-left pressure is the datum.
    div = divergence[1:]
    matrix = np.block([[mass, -div.T], [-div, np.zeros((len(div), len(div)))]])
    if extra_load is not None:
        load += extra_load
    sol = np.linalg.solve(matrix, np.r_[mass @ w + dt * load, np.zeros(len(div))])
    p = np.r_[0., sol[nf:]].reshape(ny, nx) * h / dt
    return sol[:nf], p - p.mean(), mass


def measure(refinement=1, *, retain_subfaces=False, pressure_reconstruction="elvira", symmetric_ordering=False):
    rows = []
    for nx, ny in ((5, 7), (9, 8)):
        h, dt = 1. / nx, .007
        for gas, liquid in ((1., 1000.), (100., 1000.), (1000., 1.)):
            for interface in (3. * h, 2.37 * h):
                y = np.arange(ny)[:, None] * h
                alpha = np.broadcast_to(np.clip((y + h - interface) / h, 0., 1.), (ny, nx)).copy()
                u, v = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
                static = project_rt0_velocity(u, v, dt, h, alpha, (gas, liquid), body_acceleration=(0., -.98),
                                              refinement=refinement, pressure_reconstruction=pressure_reconstruction,
                                              symmetric_ordering=symmetric_ordering)
                # Mean hydrostatic pressure in each cell, continuous across the layer.
                primitive = ((np.maximum(y+h-interface, 0.)**2 - np.maximum(y-interface, 0.)**2)
                             / (2.*h))
                pressure = -.98 * (gas * (y + .5*h) + (liquid-gas) * primitive)
                rng = np.random.default_rng(175)
                u[:, 1:-1], v[1:-1] = rng.normal(size=(ny, nx-1)), rng.normal(size=(ny-1, nx))
                result = project_rt0_velocity(u, v, dt, h, alpha, (gas, liquid), refinement=refinement,
                                              retain_subfaces=retain_subfaces, pressure_reconstruction=pressure_reconstruction,
                                              symmetric_ordering=symmetric_ordering)
                z = np.r_[result.u[:, 1:-1].ravel(), result.v[1:-1].ravel()]
                def prolong(field):
                    coords = np.arange((field.shape[1]-1) * refinement + 1) / refinement
                    samples = [np.interp(coords, np.arange(field.shape[1]), line) for line in field]
                    return np.repeat(samples, refinement, axis=0)
                uf, vf = prolong(u), prolong(v.T).T
                w = np.r_[uf[:, 1:-1].ravel(), vf[1:-1].ravel()]
                fine, pressure_fine, mass = independent_layer(
                    uf, vf, h / refinement, dt, interface, (gas, liquid), (0., 0.)
                )
                split = uf[:, 1:-1].size
                ref_u, ref_v = np.zeros_like(uf), np.zeros_like(vf)
                ref_u[:, 1:-1] = fine[:split].reshape(uf[:, 1:-1].shape)
                ref_v[1:-1] = fine[split:].reshape(vf[1:-1].shape)
                strip_errors = {}
                if retain_subfaces:
                    error = 0.
                    for k in range(refinement):
                        error = max(error, abs(result.subface_u[..., k] - ref_u[k::refinement, ::refinement]).max(),
                                    abs(result.subface_v[..., k] - ref_v[::refinement, k::refinement]).max())
                    strip_errors["subface_velocity_error_m_s"] = float(error)
                    strip_errors["subface_departure_from_mean_m_s"] = float(max(
                        abs(result.subface_u - result.u[..., None]).max(),
                        abs(result.subface_v - result.v[..., None]).max()))
                ref_u = ref_u[:, ::refinement].reshape(ny, refinement, nx+1).mean(axis=1)
                ref_v = ref_v[::refinement].reshape(ny+1, nx, refinement).mean(axis=2)
                z_ref = np.r_[ref_u[:, 1:-1].ravel(), ref_v[1:-1].ravel()]
                p_ref = pressure_fine.reshape(ny, refinement, nx, refinement).mean(axis=(1,3))
                def norm2(q):
                    return float(q @ mass @ q)
                rows.append(dict(**({"pressure_refinement": refinement} if refinement > 1 else {}),
                                 cells=[nx,ny],gas_density=gas,liquid_density=liquid, **strip_errors,
                                 interface_y_m=interface, dt_s=dt,
                                 hydrostatic_pressure_error_Pa=float(abs(static.pressure-(pressure-pressure.mean())).max()),
                                 hydrostatic_speed_m_s=float(max(abs(static.u).max(),abs(static.v).max())),
                                 reference_velocity_error_m_s=float(abs(z-z_ref).max()),
                                 reference_pressure_error_Pa=float(abs(result.pressure-p_ref).max()),
                                 **(dict(reference_fine_energy_balance=abs(norm2(w)-norm2(fine)-norm2(w-fine))/norm2(w),
                                         reference_fine_energy_ratio=norm2(fine)/norm2(w)) if refinement > 1 else
                                    dict(relative_energy_balance=abs(norm2(w)-norm2(z)-norm2(w-z))/norm2(w),
                                         projected_energy_ratio=norm2(z)/norm2(w))),
                                 divergence_per_s=float(abs(np.diff(result.u, axis=1)+np.diff(result.v, axis=0)).max()/h)))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-against", type=Path)
    p.add_argument("--refinement", choices=(1, 2), type=int, default=1)
    p.add_argument("--pressure-reconstruction", choices=("youngs", "elvira", "lvira"), default="elvira")
    p.add_argument("--retain-subfaces", action="store_true")
    p.add_argument("--symmetric-ordering", action="store_true")
    args = p.parse_args()
    rows = measure(args.refinement, retain_subfaces=args.retain_subfaces, pressure_reconstruction=args.pressure_reconstruction,
                   symmetric_ordering=args.symmetric_ordering)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(rows, json.loads(args.check_against.read_text()))
    print(json.dumps(rows, indent=2, allow_nan=False))
