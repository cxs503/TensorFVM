"""Compare the resolved first-step MAC acceleration with the finite-box gas potential."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from tensorfvm.twophase_gap.hysing_standard import make_hysing_solver
if __package__:
    from .hysing_initial_potential import interior_acceleration, interior_solution
else:
    from hysing_initial_potential import interior_acceleration, interior_solution


def disk_nodes(inner, outer, radial=12, angular=128):
    # Uniform area averages are uniform in r² and angle.
    nodes, weights = np.polynomial.legendre.leggauss(radial)
    r = np.sqrt(inner**2 + (outer**2-inner**2)*(nodes+1)/2)
    angle = (np.arange(angular)+.5)*2*np.pi/angular
    return r[:, None]*np.cos(angle), r[:, None]*np.sin(angle), weights[:, None]/(2*angular)


def mac_values(solver, x, y):
    i, j = (.5+.25*x)/solver.dx, (.5+.25*y)/solver.dy
    u = map_coordinates(solver.u.numpy(), [j-.5, i], order=1, prefilter=False)
    v = map_coordinates(solver.v.numpy(), [j, i-.5], order=1, prefilter=False)
    return np.stack((u, v), axis=-1)


def vector_rms(delta, weights):
    return float(np.sqrt(np.sum(weights*np.sum(delta**2, axis=-1))))


def study(case, grids, dt, radial, angular, *, parallel_paths=False, energy_bound=None):
    ratio = {1:.1, 2:.001}[case]
    _, coarse = interior_solution(2, ratio, 12, 16)
    _, fine = interior_solution(2, ratio, 16, 32)
    nodes = {label: disk_nodes(lo, hi, radial, angular) for label, lo, hi in
             (("core", 0., .75), ("rim", .75, 1.))}
    references = {}
    targets = {}
    for label, (x,y,w) in nodes.items():
        targets[label] = interior_acceleration(x, y, fine, .98)
        change = targets[label] - interior_acceleration(x, y, coarse, .98)
        references[label] = dict(mean_vertical_m_s2=float(np.sum(w*targets[label][...,1])),
                                 reference_refinement_rms_m_s2=vector_rms(change,w))
    rows = []
    for n in grids:
        samples = {}
        for capillary in (False, True):
            solver = make_hysing_solver(case, n, "plic", exact_disc=True, material_momentum=True,
                                        harmonic_vertex=True, conservative_stress=True,
                                        curvature="height_parabola", pressure_preconditioner="amg",
                                        surface_tension=capillary, pressure_parallel_paths=parallel_paths,
                                        pressure_link_width=1. if parallel_paths else None,
                                        pressure_link_energy_bound=energy_bound)
            initial = solver.alpha.clone()
            if dt > solver.stable_time_step():
                raise ValueError("impulse duration exceeds the stable step")
            solver.step(dt)
            if not solver.cg_diagnostics["converged"] or (initial != solver.alpha).any():
                raise ValueError("impulse requires converged projection and frozen initial volume fractions")
            samples[capillary] = {key: mac_values(solver,x,y)/dt for key,(x,y,_) in nodes.items()}
        regions = {}
        for key, (_,_,weights) in nodes.items():
            off, on, target = samples[False][key], samples[True][key], targets[key]
            regions[key] = dict(gravity_only_error_rms_m_s2=vector_rms(off-target, weights),
                                combined_error_rms_m_s2=vector_rms(on-target, weights),
                                capillary_change_rms_m_s2=vector_rms(on-off, weights),
                                combined_vertical_bias_m_s2=float(np.sum(weights*(on-target)[...,1])))
        rows.append(dict(cells_per_diameter=n, regions=regions))
    options = dict(pressure_parallel_paths=True, energy_bound=energy_bound) if parallel_paths else {}
    return dict(**options, case=case, dt_s=dt, radial_nodes=radial, angular_nodes=angular, disk_mean_reference_m_s2=.98*fine[0],
                references=references, grids=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpd", type=int, nargs="+", default=[8,16,32,64])
    p.add_argument("--dt", type=float, default=.00001)
    p.add_argument("--radial", type=int, default=24)
    p.add_argument("--angular", type=int, default=256)
    p.add_argument("--parallel-paths", action="store_true", help="use a one-cell parallel pressure strip")
    p.add_argument("--energy-bound", type=float, help="limit the pressure correction energy with parallel paths")
    p.add_argument("--check-against", type=Path, help="compare this run with its archived quadrature and impulse duration")
    args = p.parse_args()
    if not np.isfinite(args.dt) or args.dt <= 0 or min(args.cpd) < 4 or args.radial < 2 or args.angular < 8:
        p.error("require a positive finite duration and at least four cells per diameter and a quadrature of at least 2 by 8")
    if args.energy_bound is not None and not args.parallel_paths:
        p.error("--energy-bound requires --parallel-paths")
    results = [study(case, args.cpd, args.dt, args.radial, args.angular,
                     parallel_paths=args.parallel_paths, energy_bound=args.energy_bound) for case in (1,2)]
    if args.check_against:
        from check_hysing_centroid_feedback import compare
        archive = json.loads(args.check_against.read_text())
        # Individual runs are flat lists. Older archives collect several quadratures.
        groups = [archive] if archive and isinstance(archive[0], dict) else archive
        matches = [rows for rows in groups if rows
                   and rows[0].get("pressure_parallel_paths", False) == args.parallel_paths
                   and rows[0].get("energy_bound") == args.energy_bound
                   and (rows[0]["radial_nodes"], rows[0]["angular_nodes"], rows[0]["dt_s"])
                   == (args.radial, args.angular, args.dt)]
        if len(matches) != 1:
            p.error("no unique archived quadrature and step size")
        compare(results, matches[0])
    print(json.dumps(results, indent=2, allow_nan=False))
