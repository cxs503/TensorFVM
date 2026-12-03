"""Estimate the two acceleration traces at the initial Hysing gas boundary."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.hysing_initial_potential import exterior, interior_acceleration, interior_solution
from scripts.verify_hysing_impulse_field import mac_values
from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver


def traces(solver, unit_normal, dt):
    """Linearly extrapolate each Cartesian component from its own side of the circle."""
    radius = .25
    values = []
    for side in (-1, 1):
        def sample(layers):
            points = (1 + side*layers*solver.dx/radius)*unit_normal
            return mac_values(solver, *points.T)/dt
        values.append(3*sample(2) - 2*sample(3))
    return values



def check_transmission():
    # Midpoints avoid the 64 collocation angles used for the potential coefficients.
    theta = (np.arange(32) + .25)*2*np.pi/32
    normal = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    records = []
    for case, ratio in ((1, .1), (2, .001)):
        outer, inner = interior_solution(2, ratio, 16, 32)
        gas = interior_acceleration(*normal.T, inner, .98)
        for label, direction in (("normal", normal), ("tangent", tangent)):
            exact = np.sum(gas*direction, axis=-1)
            if label == "tangent":
                exact = ratio*exact - (1-ratio)*.98*direction[:,1]
            liquid = []
            for start in range(0, len(theta), 4):
                chunk = slice(start, start+4)
                _, derivative = exterior(*(2+normal[chunk]).T, *direction[chunk].T, 4, 16, 32)
                liquid.extend(.98*(derivative @ outer))
            error = float(np.max(np.abs(liquid-exact)))
            if error > 1.e-5:
                raise ValueError("exterior potential fails the interface transmission check")
            records.append(dict(case=case, component=label, max_transmission_error_m_s2=error))
    return records


def native_traces(case, n, width, parallel, bound, normal, dt):
    solver = make_hysing_solver(case, n, 'plic', exact_disc=True, surface_tension=False,
                                material_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, pressure_preconditioner='amg',
                                pressure_link_width=width, pressure_parallel_paths=parallel,
                                pressure_link_energy_bound=bound)
    initial = solver.alpha.clone()
    solver.step(dt)
    if not solver.cg_diagnostics['converged'] or (solver.alpha != initial).any():
        raise ValueError("pressure impulse requires converged projection and frozen phase fractions")
    return traces(solver, normal, dt)


def measure(cells, angles):
    theta = (np.arange(angles) + .5)*2*np.pi/angles
    normal = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tangent = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    dt = .00001
    rows = []
    for case, ratio in ((1, .1), (2, .001)):
        _, interior = interior_solution(2, ratio, 16, 32)
        exact = interior_acceleration(*normal.T, interior, .98)
        # Tangential Euler equations share the interface pressure gradient;
        # both phases feel the same downward gravitational acceleration.
        exact_jump = (1-ratio)*np.sum((exact - np.array([0., -.98]))*tangent, axis=-1)
        for n in cells:
            for label, width, parallel, bound in (
                    ("arithmetic", None, False, None), ("series", 1., False, None),
                    ("parallel", 1., True, None), ("limited_parallel", 1., True, 1.25)):
                gas, liquid = native_traces(case, n, width, parallel, bound, normal, dt)
                jump = gas - liquid
                def rms(v):
                    return float(np.sqrt(np.mean(v**2)))
                rows.append(dict(case=case, cells_per_diameter=n, rule=label,
                                 reference_tangent_rms_m_s2=rms(exact_jump),
                                 tangent_jump_error_rms_m_s2=rms(np.sum(jump*tangent,axis=-1)-exact_jump),
                                 normal_jump_error_rms_m_s2=rms(np.sum(jump*normal,axis=-1)),
                                 gas_trace_vector_rms_m_s2=rms(np.linalg.norm(gas-exact,axis=-1))))
    return dict(angles=angles, dt_s=dt, rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpd', nargs='+', type=int, default=[8, 16, 32, 64])
    p.add_argument('--reference-only', action='store_true')
    p.add_argument('--angles', type=int, default=256)
    p.add_argument('--check-against', type=Path)
    args = p.parse_args()
    if min(args.cpd) < 8 or args.angles < 8:
        p.error("trace extrapolation requires at least eight cells per diameter and eight angles")
    report = check_transmission() if args.reference_only else measure(args.cpd, args.angles)
    if args.check_against:
        from scripts.check_hysing_centroid_feedback import compare
        compare(report, json.loads(args.check_against.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
