"""Measure conserved phase volume in connected cell sets over a gas-fraction threshold sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from tensorfvm.twophase_gap import make_hysing_solver
from tensorfvm.vof_plic import cut_centered_moments, reconstruct
if __package__:
    from .verify_hysing_featflow import records, SOURCE, polygon_gas_loop, satellite_offsets
    from .verify_hysing_geometric_overlap import advance
    from .verify_hysing_reference_grid import cell_fractions
else:
    from verify_hysing_featflow import records, SOURCE, polygon_gas_loop, satellite_offsets
    from verify_hysing_geometric_overlap import advance
    from verify_hysing_reference_grid import cell_fractions


def component_inventory(alpha, dx, dy, thresholds, neighbours, *, gas_moments=None):
    gas = (1.-alpha).detach().cpu().numpy()
    if gas_moments is None:
        normal, _ = reconstruct(alpha, plane_tolerance=0.)
        gas_moments = -cut_centered_moments(alpha, normal)
    if gas_moments.shape != (*alpha.shape, 2):
        raise ValueError("supply two centred gas moments per cell")
    moments = gas_moments.detach().cpu().numpy()
    ny, nx = gas.shape
    # The moments are relative to cell centres in unit-cell coordinates.
    xmass = dx*(gas*(np.arange(nx)[None, :]+.5) + moments[..., 0])
    ymass = dy*(gas*(np.arange(ny)[:, None]+.5) + moments[..., 1])
    structure = generate_binary_structure(2, {4:1, 8:2}[neighbours])
    result = []
    for level in thresholds:
        if not 0. < level <= 1.:
            raise ValueError("minimum gas fraction must be in (0,1]")
        labels, count = label(gas >= level, structure=structure)
        def totals(values):
            return np.bincount(labels.ravel(), weights=values.ravel(), minlength=count+1)
        masses, xs, ys = totals(gas), totals(xmass), totals(ymass)
        loops = [dict(area_m2=float(masses[k]*dx*dy), centroid_x_m=float(xs[k]/masses[k]),
                      centroid_y_m=float(ys[k]/masses[k])) for k in range(1,count+1)]
        result.append(dict(threshold=level, neighbours=neighbours, components=sorted(
            loops, key=lambda item:-item["area_m2"]), excluded_gas_m2=float(masses[0]*dx*dy)))
    return result


def detached_summary(inventory, native):
    """Account for all gas, including secondary fragments and subthreshold cells."""
    components = inventory["components"]
    parent = components[0]["area_m2"] if components else 0.
    detached = sum(c["area_m2"] for c in components[1:])
    offsets = satellite_offsets(native, components)
    return dict(threshold=inventory["threshold"], count=len(components), parent_m2=parent,
                detached_m2=detached, excluded_m2=inventory["excluded_gas_m2"],
                total_m2=parent + detached + inventory["excluded_gas_m2"],
                largest_by_side={side: row["numerical"] for side, row in offsets.items()})


def reference_inventory(directory, n):
    """Measure all three original terminal shapes on the same observation grid."""
    spacing = .5/n
    groups = {}
    for name, _, outlines, hashes in records(directory, 2):
        gas = cell_fractions(outlines, 2*n, 4*n, spacing, spacing)
        budgets = []
        for neighbours in (4, 8):
            inventory = component_inventory(1.-gas, spacing, spacing, (.01, .1, .5), neighbours)
            for row in inventory:
                summary = detached_summary(row, [])
                summary.pop("largest_by_side")
                budgets.append(dict(neighbours=neighbours, **summary))
        groups[name] = dict(native_contours=len(outlines), files_sha256=hashes, budgets=budgets)
    return dict(cpd=n, time_s=3., source=SOURCE, groups=groups)


def run(directory, n, affine=False, start=1.5, history_hz=0):
    group, _, outlines, hashes = next(records(directory,2))
    native = [polygon_gas_loop(p) for p in outlines]
    solver = make_hysing_solver(2,n,"plic",conservative_stress=True,harmonic_vertex=True,
                                flux_corrected_momentum=True,mass_momentum=True,
                                implicit_viscous_stress=True,pressure_preconditioner="amg")
    advance(solver,start)
    solver.tp.csf_curvature = "component_facet"
    solver.tp.plic_linear_face_flux = affine
    history = []
    if history_hz:
        for index in range(history_hz + 1):
            advance(solver, 2. + index/history_hz)
            if history and solver.time <= history[-1]["time_s"]:
                continue
            inventory = component_inventory(solver.alpha, solver.dx, solver.dy, (.01, .1, .5), 4)
            history.append(dict(time_s=solver.time, thresholds=[
                detached_summary(item, native) for item in inventory]))
    advance(solver,3.)
    reference = 1.-cell_fractions(outlines,solver.nx,solver.ny,solver.dx,solver.dy)
    comparisons = []
    for neighbours in (4,8):
        levels = (1.e-6, .01, .1, .25, .5, .75)
        measured = component_inventory(solver.alpha,solver.dx,solver.dy,levels,neighbours)
        exact = component_inventory(reference,solver.dx,solver.dy,levels,neighbours)
        for m,e in zip(measured,exact):
            comparisons.append(dict(numerical=m, reference=e,
                                    offsets=satellite_offsets(native,m["components"]),
                                    matched_offsets=satellite_offsets(e["components"],m["components"])))
    return dict(cpd=n, affine_face=affine, start_s=start, time_s=solver.time, reference_group=group,
                source=SOURCE, files_sha256=hashes, comparisons=comparisons, history_hz=history_hz, history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[32])
    parser.add_argument("--linear-face-flux",action="store_true")
    parser.add_argument("--start",type=float,choices=(0.,1.,1.5,2.),default=1.5)
    parser.add_argument("--references-only", action="store_true",
                        help="measure all three published terminal shapes without advancing a solver")
    parser.add_argument("--history-hz", type=int, default=0,
                        help="record four-neighbour component budgets from 2 to 3 s")
    args=parser.parse_args()
    if args.history_hz < 0:
        parser.error("history frequency must be nonnegative")
    if any(n<8 or n%8 for n in args.cpd):
        parser.error("use positive multiples of eight cells per diameter")
    if args.references_only:
        results = [reference_inventory(args.directory, n) for n in args.cpd]
    else:
        results = [run(args.directory, n, args.linear_face_flux, args.start, args.history_hz)
                   for n in args.cpd]
    print(json.dumps(results, indent=2, allow_nan=False))
