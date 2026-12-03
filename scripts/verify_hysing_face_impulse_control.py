"""Measure cross-interface MAC observation effects using the exact two-fluid field."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
if __package__:
    from .hysing_initial_potential import interior_acceleration, interior_solution
    from .verify_hysing_impulse_field import disk_nodes, mac_values, vector_rms
else:
    from hysing_initial_potential import interior_acceleration, interior_solution
    from verify_hysing_impulse_field import disk_nodes, mac_values, vector_rms


def transmission_field(x, y, interior, ratio):
    """Interior and local exterior expansion of the acceleration near the circle."""
    z = np.asarray(x) + 1j*np.asarray(y)
    disc = abs(z) <= 1
    field = np.empty((*z.shape, 2))
    field[disc] = interior_acceleration(z[disc].real, z[disc].imag, interior, .98)
    # Outside each mode has radial parts A r^k + B r^-k. On the circle,
    # potential continuity with buoyancy fixes A+B and normal continuity A-B.
    boundary = ratio*interior.copy()
    boundary[0] -= 1-ratio
    regular = (boundary + interior)/2
    singular = (boundary - interior)/2
    k = np.arange(1,len(interior)+1)
    w = z[~disc]
    base = interior_acceleration(w.real, w.imag, regular, .98)
    # Im(z^-k) reverses the angular sine sign of decaying modes.
    derivative = -k*np.where(k%2, -singular, singular)*w[:,None]**(-k-1)
    base[:,0] += .98*np.where(k%2, derivative.imag, derivative.real).sum(axis=-1)
    base[:,1] += .98*np.where(k%2, derivative.real, -derivative.imag).sum(axis=-1)
    field[~disc] = base
    return field


def analytic_faces(n, interior, ratio, axis, quadrature):
    """Staggered point samples and line averages split at the disk crossings."""
    h = 2/n  # cell width in bubble radii
    shape = (4*n,2*n+1) if axis==0 else (4*n+1,2*n)
    j,i = np.indices(shape)
    x = (i+.5*axis)*h-2
    y = (j+.5*(1-axis))*h-2
    near = x*x+y*y <= (1+2*h)**2
    points, averages = np.zeros(shape), np.zeros(shape)
    points[near] = transmission_field(x[near],y[near],interior,ratio)[:,axis]
    normal, tangent = (x[near],y[near]) if axis==0 else (y[near],x[near])
    half = np.sqrt(np.maximum(0.,1-normal**2))
    lo, hi = tangent-h/2, tangent+h/2
    bounds = [lo, np.clip(-half,lo,hi), np.clip(half,lo,hi), hi]
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    avg = np.zeros(len(normal))
    for start, end in zip(bounds[:-1], bounds[1:]):
        t = .5*(start+end)[:,None] + .5*(end-start)[:,None]*nodes
        fixed = np.broadcast_to(normal[:,None],t.shape)
        xx, yy = (fixed,t) if axis==0 else (t,fixed)
        velocity = transmission_field(xx,yy,interior,ratio)[...,axis]
        avg += (end-start)/(2*h)*(velocity@weights)
    averages[near] = avg
    return points, averages


def sample_faces(faces,x,y,n):
    i,j = (.5+.25*x)*2*n, (.5+.25*y)*2*n
    return np.stack([map_coordinates(faces[0], [j-.5,i], order=1, prefilter=False),
                     map_coordinates(faces[1], [j,i-.5], order=1, prefilter=False)], axis=-1)


def study(case, grids, quadrature):
    ratio = {1:.1,2:.001}[case]
    _, interior = interior_solution(2,ratio,16,32)
    rows = []
    for n in grids:
        u, v = [analytic_faces(n,interior,ratio,a,quadrature) for a in (0,1)]
        solver = make_hysing_solver(case,n,"plic",exact_disc=True,material_momentum=True,
                                    harmonic_vertex=True,conservative_stress=True,curvature="height_parabola",
                                    surface_tension=False,pressure_preconditioner="amg")
        dt = 1e-5
        solver.step(dt)
        if not solver.cg_diagnostics["converged"]:
            raise ValueError("unconverged gravity projection")
        regions = {}
        for label,lo,hi in (("core",0.,.75),("rim",.75,1.)):
            x,y,w = disk_nodes(lo,hi,48,512)
            target = interior_acceleration(x,y,interior,.98)
            computed = mac_values(solver,x,y)/dt
            result = {}
            for method,faces in zip(("face_point","face_average"),zip(u,v)):
                sample = sample_faces(faces,x,y,n)
                observation, numerical = sample-target, computed-sample
                cross = float(2*np.sum(w[...,None]*observation*numerical))
                total = vector_rms(computed-target,w)
                obs, num = vector_rms(observation,w), vector_rms(numerical,w)
                if not np.isclose(total**2, obs**2+num**2+cross, atol=1e-13,rtol=1e-12):
                    raise ValueError("inconsistent squared-error budget")
                result[method] = dict(observation_rms_m_s2=obs, numerical_minus_sample_rms_m_s2=num,
                                      cross_term_m2_s4=cross, combined_rms_m_s2=total)
            regions[label] = result
        rows.append(dict(cells_per_diameter=n,regions=regions))
    return dict(case=case, dt_s=dt, face_gauss_order=quadrature, grids=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd", type=int, nargs="+", default=[8,16,32,64])
    p.add_argument("--face-order", type=int, default=8)
    p.add_argument("--check-against", type=Path)
    a = p.parse_args()
    if min(a.cpd)<4 or a.face_order<2:
        p.error("require at least four cells per diameter and two Gauss nodes")
    results = [study(case,a.cpd,a.face_order) for case in (1,2)]
    if a.check_against:
        from check_hysing_centroid_feedback import compare
        compare(results, json.loads(a.check_against.read_text()))
    print(json.dumps(results,indent=2,allow_nan=False))
