"""Intersect reconstructed gas directly with independent digitized Hysing outlines."""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from tensorfvm.twophase_gap.hysing_gate import interface_geometry
from tensorfvm.vof_plic import common_gas_fraction, gas_area_in_trapezoid, reconstruct
if __package__:
    from .verify_hysing_reference_grid import cell_fractions, reference_slabs, reference_traces, SKIRT_CUT_M
    from .verify_hysing_units import make_hysing_solver
else:
    from verify_hysing_reference_grid import cell_fractions, reference_slabs, reference_traces, SKIRT_CUT_M
    from verify_hysing_units import make_hysing_solver


def common_with_reference(alpha, dx, dy, traces, reconstruction="youngs"):
    """Integrate each reference trapezoid intersected with the local gas half-plane."""
    ny, nx = alpha.shape
    normal, cut = reconstruct(alpha, method=reconstruction, plane_tolerance=0.)
    blocks = []
    indices = []
    for j, lower, upper, left, right in reference_slabs(traces, ny, dx, dy):
        cols = np.arange(max(0, math.floor(left[0]/dx)), min(nx, math.ceil(right[0]/dx)))
        if not len(cols):
            continue
        lh = .5*(upper-lower)
        # The reference edges do not cross a grid face inside this slab.
        def ends(edge):
            x, slope = edge
            return ((x-lh*slope)/dx-cols).clip(0.,1.), ((x+lh*slope)/dx-cols).clip(0.,1.)

        lb, lt = ends(left)
        rb, rt = ends(right)
        blocks.append(np.stack((lb, rb, lt, rt, np.full(len(cols),lower/dy-j), np.full(len(cols),upper/dy-j))))
        indices.append(j*nx+cols)
    result = torch.zeros_like(cut).flatten()
    if indices:
        idx = torch.as_tensor(np.concatenate(indices), device=alpha.device)
        coords = torch.as_tensor(np.concatenate(blocks,axis=1), dtype=cut.dtype, device=alpha.device)
        n = normal.reshape(-1,2)[idx]
        area = gas_area_in_trapezoid(*coords, n[:,0], n[:,1], cut.flatten()[idx])
        result.index_add_(0, idx, area)
    return result.reshape(alpha.shape)


def overlap_metrics(a, b, common, dx, dy):
    cut = round(SKIRT_CUT_M/dy)
    if not math.isclose(cut*dy, SKIRT_CUT_M, rel_tol=0., abs_tol=1.e-14):
        raise ValueError("skirt cut must coincide with a horizontal face")
    result = {}
    for label, rows in (("full",slice(None)), ("skirt",slice(cut))):
        total = float(a[rows].sum()+b[rows].sum())*dx*dy
        intersection = float(common[rows].sum())*dx*dy
        upper = float(torch.minimum(a[rows],b[rows]).sum())*dx*dy
        union = total-intersection
        result[label] = dict(common_m2=intersection, union_m2=union, symmetric_difference_m2=total-2.*intersection,
                             geometric_jaccard=intersection/union if union else 1.,
                             grid_jaccard=upper/(total-upper) if total>upper else 1.,
                             unshared_within_cell_m2=upper-intersection)
    return result


def compare(alpha, dx, dy, checkout, reconstruction="youngs", *, case=2):
    ny,nx = alpha.shape
    reports = {}
    for name, ref, traces in reference_traces(checkout, case):
        gas = cell_fractions(traces,nx,ny,dx,dy).to(alpha.device)
        common = common_with_reference(alpha,dx,dy,traces,reconstruction)
        reports[name] = dict(source=ref["source"], **overlap_metrics(1.-alpha, gas, common,dx,dy))
    return reports


def satellite_footprints(traces):
    """Select the two detached TP2D traces below the skirt cut, ordered left to right."""
    satellites = [line for line in traces if max(y for x, y in line) < SKIRT_CUT_M]
    if len(satellites) != 2:
        raise ValueError("expected two terminal TP2D satellite outlines below the skirt cut")
    return sorted(satellites, key=lambda line: min(x for x, y in line))


def footprint_occupancy(alpha, dx, dy, trace):
    """Measure gas inside one fixed closed reference outline, including partial cells."""
    ny, nx = alpha.shape
    reference = cell_fractions([trace], nx, ny, dx, dy)
    area = float(reference.sum()) * dx * dy
    if area <= 0.:
        raise ValueError("reference footprint must have positive area inside the grid")
    common = common_with_reference(alpha, dx, dy, [trace])
    gas_area = float(common.sum()) * dx * dy
    return dict(footprint_m2=area, gas_m2=gas_area, occupied_fraction=gas_area / area)


def reference_pair_overlaps(checkout):
    """Use polygon union area and inclusion-exclusion to intersect independent references."""
    # Eight cells per diameter align the skirt face. Subcell integration gives
    # the continuous polygon area independent of the integration grid.
    n = 8
    h = .5/n
    refs = {name: (ref["source"], traces, cell_fractions(traces, 2*n, 4*n, h, h))
            for name, ref, traces in reference_traces(checkout)}
    results = []
    for left, right in combinations(refs, 2):
        source_a, traces_a, a = refs[left]
        source_b, traces_b, b = refs[right]
        union = cell_fractions(traces_a + traces_b, 2*n, 4*n, h, h)
        common = (a+b-union).clamp_min(0.)
        metrics = overlap_metrics(a, b, common, h, h)
        results.append(dict(groups=[left, right], sources=[source_a, source_b],
                            integration_cells_per_diameter=n, **metrics))
    return results


def gas_occupancy(gas):
    """Summarize gas concentration in a region of equal-area finite volumes."""
    total = float(gas.sum())
    squared = float(gas.square().sum())
    majority = gas >= .5
    return dict(equivalent_full_cells=total,
                effective_occupied_cells=total**2/squared if squared else 0.,
                peak_gas_fraction=float(gas.max()),
                majority_gas_cells=int(majority.sum()),
                gas_share_in_majority_cells=float(gas[majority].sum())/total if total else None)


def paired_state(a, b, nominal_time):
    common = common_gas_fraction(a.alpha, b.alpha, reconstruction=a.tp.plic_reconstruction,
                                 other_reconstruction=b.tp.plic_reconstruction)
    result = dict(nominal_time_s=nominal_time,
                  overlap=overlap_metrics(1.-a.alpha, 1.-b.alpha, common, a.dx, a.dy))
    for key, solver in (("sampled", a), ("integrated", b)):
        geom = interface_geometry(solver.alpha, solver.dx, solver.dy)
        row = round(SKIRT_CUT_M/solver.dy)
        result[key] = dict(time_s=solver.time, gas_loops=geom["gas_loops"], bounds_m=geom["bounds_m"],
                           contour_length_m=geom["contour_length_m"], gas_area_m2=geom["gas_area_m2"],
                           skirt_area_m2=float((1.-solver.alpha[:row]).sum())*solver.dx*solver.dy,
                           skirt_occupancy=gas_occupancy(1.-solver.alpha[:row]))
    return result


def advance(solver, target):
    for end in (1., 1.5, 2., 2.5, 3.):
        while solver.time < min(target, end):
            solver.step(min(end-solver.time, solver.stable_time_step()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout",type=Path)
    parser.add_argument("--cpd",type=int,nargs="+",default=[16,32])
    parser.add_argument("--pressure-preconditioner",choices=("amg","jacobi"),default="amg")
    parser.add_argument("--exact-disc",action="store_true")
    parser.add_argument("--case", type=int, choices=(1, 2), default=2)
    parser.add_argument("--flux-corrected-momentum", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-initializations", action="store_true")
    mode.add_argument("--reference-control", action="store_true", help="reconstruct each independent outline on the grid")
    mode.add_argument("--satellite-occupancy", action="store_true",
                      help="measure gas in the two fixed terminal TP2D satellite footprints over time")
    mode.add_argument("--reference-pairs", action="store_true", help="intersect the independent contour polygons")
    parser.add_argument("--times", type=float, nargs="+", default=[2., 2.25, 2.4, 2.5, 3.])
    args=parser.parse_args()
    if any(n <= 0 or n % 8 for n in args.cpd):
        parser.error("use positive multiples of eight to align the skirt cut with a grid face")
    if args.times != sorted(set(args.times)) or not all(0. <= t <= 3. for t in args.times):
        parser.error("use distinct increasing times between 0 and 3 s")
    if args.exact_disc and args.compare_initializations:
        parser.error("the paired comparison already includes the exact disk")
    if args.case == 1 and (args.reference_pairs or args.satellite_occupancy or args.compare_initializations):
        parser.error("the reference-pair, detached-satellite and paired breakup controls use Case 2")
    if args.flux_corrected_momentum and (args.reference_pairs or args.reference_control):
        parser.error("momentum flux applies only to runs that advance the solver")
    if args.reference_pairs:
        print(json.dumps(reference_pair_overlaps(args.checkout), indent=2, allow_nan=False))
        raise SystemExit(0)
    out = {}
    for n in args.cpd:
        def solver(exact):
            return make_hysing_solver(args.case,n,"plic",mass_momentum=True,conservative_stress=True,harmonic_vertex=True,
                                      pressure_preconditioner=args.pressure_preconditioner,exact_disc=exact, flux_corrected_momentum=args.flux_corrected_momentum)

        if args.reference_control:
            h = .5/n
            out[n] = {}
            for group, ref, traces in reference_traces(args.checkout, args.case):
                gas = cell_fractions(traces, 2*n, 4*n, h, h)
                out[n][group] = {"source":ref["source"]}
                for method in ("youngs","elvira"):
                    common = common_with_reference(1.-gas,h,h,traces,method)
                    out[n][group][method] = overlap_metrics(gas, gas, common,h,h)
        elif args.satellite_occupancy:
            state = solver(args.exact_disc)
            _, ref, traces = next(entry for entry in reference_traces(args.checkout) if entry[0] == "TP2D")
            satellites = satellite_footprints(traces)
            projected = 1. - cell_fractions(traces, state.nx, state.ny, state.dx, state.dy)
            control = [footprint_occupancy(projected, state.dx, state.dy, tr) for tr in satellites]
            samples = []
            for target in args.times:
                advance(state, target)
                samples.append(dict(nominal_time_s=target, time_s=state.time, footprints=[
                    footprint_occupancy(state.alpha, state.dx, state.dy, trace) for trace in satellites]))
            out[n] = dict(source=ref["source"], exact_disc=args.exact_disc, reference_reconstructed_on_same_grid=control, samples=samples)
        elif args.compare_initializations:
            a, b = solver(False), solver(True)
            out[n] = []
            for t in args.times:
                for state in (a,b):
                    advance(state, t)
                out[n].append(paired_state(a,b,t))
        else:
            s = solver(args.exact_disc)
            advance(s, 3.)
            out[n] = compare(s.alpha,s.dx,s.dy,args.checkout,case=args.case)
    print(json.dumps(out,indent=2,allow_nan=False))
