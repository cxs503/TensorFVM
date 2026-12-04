"""Measure the frozen viscous stability margin of the two published bubble releases."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
import torch

from scripts.check_hysing_centroid_feedback import compare
from tensorfvm.twophase_gap.hysing_standard import HysingUnitScales, make_hysing_solver


def energy_matrix(alpha, h, gas_density, gas_viscosity):
    """Assemble the SI strain energy with zero normal wall velocities eliminated."""
    ny, nx = alpha.shape
    rho = alpha * 1000. + (1. - alpha) * gas_density
    mu = 1. / (alpha / 10. + (1. - alpha) / gas_viscosity)
    u = np.full((ny, nx + 1), -1)
    v = np.full((ny + 1, nx), -1)
    nu = ny * (nx - 1)
    nv = (ny - 1) * nx
    u[:, 1:-1] = np.arange(nu).reshape(ny, nx - 1)
    v[1:-1] = nu + np.arange(nv).reshape(ny - 1, nx)
    weights, rows, columns, values = [], [], [], []

    def add(weight, indices, signs):
        for index, sign in zip(indices, signs, strict=True):
            if index >= 0:
                rows.append(len(weights))
                columns.append(index)
                values.append(sign / h)
        weights.append(weight)

    for j, i in np.ndindex(ny, nx):
        add(2 * mu[j, i], u[j, i:i+2], (-1, 1))
        add(2 * mu[j, i], v[j:j+2, i], (-1, 1))
    for j in range(1, ny):
        for i in range(1, nx):
            viscosity = 4. / np.sum(1. / mu[j-1:j+1, i-1:i+1])
            add(viscosity, (u[j,i], u[j-1,i], v[j,i], v[j,i-1]), (1,-1,1,-1))
    # Each no-slip lid is half a cell from its tangential velocity location.
    for j in (0, ny-1):
        for i in range(1, nx):
            add(mu[j,i-1] + mu[j,i], (u[j,i],), (1,))
    strain = sparse.csr_matrix((values, (rows, columns)), shape=(len(weights), nu+nv))
    mass = np.r_[((rho[:,1:] + rho[:,:-1]) / 2).ravel(),
                 ((rho[1:] + rho[:-1]) / 2).ravel()]
    normalised = strain @ sparse.diags(1. / np.sqrt(mass))
    return normalised.T @ sparse.diags(weights) @ normalised, mass, nu


def solver(case, cells, units):
    return make_hysing_solver(case, cells, 'plic', unit_scales=units, conservative_stress=True,
                              harmonic_vertex=True, exact_disc=True)


def viscous_spectrum(s, h, gas_density, gas_viscosity):
    """Compare the independent SI energy eigenpair with the solver stress action."""
    matrix, mass, nu = energy_matrix(s.alpha.numpy(), h, gas_density, gas_viscosity)
    seed = np.random.default_rng(859).normal(size=len(mass))
    eigenvalues, vectors = eigsh(matrix, k=1, which='LA', v0=seed, tol=1.e-11)
    rate = float(eigenvalues[0])
    mode = vectors[:,0] / np.sqrt(mass)
    u, v = torch.zeros_like(s.u), torch.zeros_like(s.v)
    u[:,1:-1] = torch.from_numpy(mode[:nu].reshape(u[:,1:-1].shape))
    v[1:-1] = torch.from_numpy(mode[nu:].reshape(v[1:-1].shape))
    fu, fv = s._hysing_stress_forces(u,v)
    residual = np.r_[fu.numpy().ravel(),fv.numpy().ravel()] / np.sqrt(mass) + rate*vectors[:,0]
    relative_residual = float(np.linalg.norm(residual) / rate)
    bound = s._stress_viscous_rate()
    if relative_residual > 1.e-9 or rate > bound*(1.+1.e-12):
        raise ArithmeticError("independent viscous spectrum disagrees with solver")
    return rate, bound, relative_residual


def measure():
    rows = []
    for case, gas_density, gas_viscosity, sigma in ((1,100.,1.,24.5), (2,1.,.1,1.96)):
        for cells in (8,16,32):
            h = .5 / cells
            s = solver(case, cells, HysingUnitScales(1.,1.,1.))
            rate, bound, relative_residual = viscous_spectrum(s, h, gas_density, gas_viscosity)
            capillary = .5 * math.sqrt(1000. * h**3 / (2*math.pi*sigma))
            expected = min(2./bound, capillary)
            clocks = []
            for units in (HysingUnitScales(1.,1.,1.), HysingUnitScales(.5,.7,1000.),
                          HysingUnitScales(.37,.43,823.)):
                run = solver(case,cells,units)
                dt = run.stable_time_step() * units.length_m / units.velocity_m_s
                if not math.isclose(dt,expected,rel_tol=2.e-13):
                    raise ArithmeticError("initial step disagrees with SI clock")
                clocks.append(dt)
            rows.append(dict(case=case, cells_per_diameter=cells, viscous_rate_per_s=rate,
                             rate_bound_per_s=bound, eigenmode_relative_residual=relative_residual,
                             viscous_euler_limit_s=2./rate, viscous_clock_s=2./bound,
                             capillary_clock_s=capillary, stable_steps_s=clocks,
                             fraction_of_viscous_limit=clocks[0]*rate/2.))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-against',type=Path)
    args = p.parse_args()
    result = measure()
    if args.check_against:
        compare(result,json.loads(args.check_against.read_bytes()))
    print(json.dumps(result,indent=2,allow_nan=False))
