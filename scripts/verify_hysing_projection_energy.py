"""Measure frozen MAC projection gain in two discrete kinetic-energy norms."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, splu
import torch

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def incidence(ny, nx):
    cells = np.arange(ny*nx).reshape(ny,nx)
    lo = np.r_[cells[:,:-1].ravel(),cells[:-1,:].ravel()]
    hi = np.r_[cells[:,1:].ravel(),cells[1:,:].ravel()]
    faces = np.arange(lo.size)
    return coo_matrix((np.r_[np.ones(lo.size),-np.ones(lo.size)],
                       (np.r_[lo,hi],np.r_[faces,faces])),shape=(cells.size,lo.size)).tocsr()


def energy_gain(divergence, pressure_mass, energy_mass):
    # Delete one redundant conservation equation to ground the Neumann solve.
    d = divergence[:-1].tocsr()
    mobility = 1 / pressure_mass
    pressure = splu((d.multiply(mobility) @ d.T).tocsc())
    root_mass = np.sqrt(energy_mass)

    def project(u):
        return u - mobility * (d.T @ pressure.solve(d @ u))

    def s(u):
        return root_mass * project(u/root_mass)

    def st(u):
        f = root_mass * u
        return (f - d.T @ pressure.solve(d @ (mobility*f), trans='T')) / root_mass

    size = len(energy_mass)
    gram = LinearOperator((size,size),matvec=lambda v: st(s(v)),dtype=float)
    start = np.random.default_rng(1973).standard_normal(size)
    values,vectors = eigsh(gram,k=1,which='LA',tol=1e-11,v0=start)
    value = float(values[0])
    vector = vectors[:,0]
    if vector[np.argmax(abs(vector))] < 0:
        vector = -vector
    residual = np.linalg.norm(gram @ vector - value*vector)
    if residual > 1.e-8 * max(1.,value):
        raise ValueError("largest singular mode did not converge")
    return value, vector/root_mass, project


def four_cell_control():
    geom = [1,2,3,4]
    pressure = [4,1,5,2]
    # The divergence-free subspace has a single circulation with equal
    # absolute speed on each face. Its weighted projector is rank one.
    exact = sum(geom)*sum(Fraction(p*p,m) for p,m in zip(pressure,geom))/sum(pressure)**2
    actual, _, _ = energy_gain(incidence(2,2),np.asarray(pressure),np.asarray(geom))
    if abs(actual-float(exact)) > 1e-12:
        raise ValueError("four-cell circulation differs from the rational reference")
    return dict(reference=str(exact),gain=actual)


def measure(case, cpd, rule, *, energy_bound=None):
    solver = make_hysing_solver(case,cpd,"plic",exact_disc=True, pressure_link_energy_bound=energy_bound,
                                pressure_link_width=None if rule=="arithmetic" else 1.,
                                pressure_parallel_paths=rule=="parallel")
    rho = solver.rho_field
    def pack(x,y):
        return np.r_[x.numpy().ravel(),y.numpy().ravel()]
    bulk = pack(.5*(rho[:,1:]+rho[:,:-1]),.5*(rho[1:]+rho[:-1]))
    mass = pack(*solver._projection_face_densities())
    div = incidence(solver.ny,solver.nx)
    gain, witness, project = energy_gain(div,mass,bulk)
    if np.array_equal(mass,bulk):
        pressure_gain = gain
    else:
        pressure_gain, _, _ = energy_gain(div,mass,mass)
    if abs(pressure_gain-1.) > 1e-8:
        raise ValueError("sealed projection violated its kinetic-energy norm")
    # Independent check through the actual TensorFVM PCG and MAC correction.
    n = solver.u[:,1:-1].numel()
    u, v = torch.zeros_like(solver.u),torch.zeros_like(solver.v)
    u[:,1:-1] = torch.from_numpy(witness[:n]).reshape_as(u[:,1:-1])
    v[1:-1] = torch.from_numpy(witness[n:]).reshape_as(v[1:-1])
    dp = solver._projection_pressure(u,v,.01)
    a,b = solver._velocity_correction(u,v,dp,.01)
    actual = pack(a[:,1:-1],b[1:-1])
    def ratio(before,after,metric):
        return float(np.dot(metric,after**2)/np.dot(metric,before**2))
    observed = ratio(witness,actual,bulk)
    if not solver.cg_diagnostics['converged'] or abs(observed-gain) > 1.e-7*max(1.,gain):
        raise ValueError("native projection did not reproduce the predicted energy gain")
    # Constant downward acceleration on the interior vertical faces, closed walls.
    gravity = np.r_[np.zeros(n),-np.ones(witness.size-n)]
    projected = project(gravity)
    return dict(case=case,cells_per_diameter=cpd,rule=rule,interior_faces=witness.size,
                max_bulk_energy_ratio=gain,native_witness_energy_ratio=observed,
                max_pressure_mass_energy_ratio=pressure_gain,
                gravity_bulk_energy_ratio=ratio(gravity,projected,bulk),
                gravity_pressure_energy_ratio=ratio(gravity,projected,mass))


def compare(actual,reference):
    if isinstance(actual,dict):
        if actual.keys()!=reference.keys():raise ValueError("archive keys differ")
        for k in actual: compare(actual[k],reference[k])
    elif isinstance(actual,list):
        for a,b in zip(actual,reference,strict=True):compare(a,b)
    elif isinstance(actual,float):
        np.testing.assert_allclose(actual,reference,rtol=5e-8,atol=2e-10)
    elif actual!=reference:
        raise ValueError("archive metadata differs")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolutions",nargs="+",type=int,default=[8,16,32])
    p.add_argument("--check-against",type=Path)
    args=p.parse_args()
    output=dict(circulation=four_cell_control(),runs=[measure(case,n,rule) for case in (1,2)
                for n in args.resolutions for rule in ('arithmetic','series','parallel')])
    if args.check_against:
        compare(output,json.loads(args.check_against.read_text()))
    print(json.dumps(output,indent=2,allow_nan=False))
