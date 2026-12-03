"""Quantify geometric loss at fixed gas volume in a Hysing fine-grid snapshot."""
import argparse
import json

import torch

from tensorfvm.vof_plic import (centroid_band_normal, moment_aligned_normal, nested_band_gas_fraction, nested_common_gas_fraction,
                                reconstruct, reconstruct_gas_moments, restrict_centered_moments)
from verify_hysing_geometric_overlap import advance, overlap_metrics
from verify_hysing_units import make_hysing_solver


def measure(solver, factors, *, compare_bands=False):
    fine = solver.alpha
    fine_moments = reconstruct_gas_moments(fine, method=solver.tp.plic_reconstruction)
    rows = []
    for factor in factors:
        parent, liquid_moments = restrict_centered_moments(fine, -fine_moments, (factor, factor))
        gas, moments = 1.-parent, -liquid_moments
        for method in ("youngs", "elvira", "lvira", "moment_aligned"):
            common = nested_common_gas_fraction(parent, fine, reconstruction="youngs" if method == "moment_aligned" else method,
                                                coarse_gas_moments=moments if method == "moment_aligned" else None,
                                                fine_reconstruction=solver.tp.plic_reconstruction)
            regions = overlap_metrics(gas, gas, common, factor*solver.dx, factor*solver.dy)
            rows.append(dict(factor=factor, coarse_reconstruction=method, regions=regions))
        if compare_bands:
            youngs, _ = reconstruct(parent, plane_tolerance=0.)
            aligned = moment_aligned_normal(parent, liquid_moments, youngs)
            centroid_normal, _ = centroid_band_normal(gas, moments, aligned)
            axis_x = torch.zeros_like(youngs)
            axis_x[..., 0] = 1.
            for name, direction in (("band_x", axis_x), ("band_y", axis_x.flip(-1)),
                                    ("band_youngs", youngs), ("band_moment_aligned", aligned),
                                    ("band_centroid_fit", centroid_normal)):
                common = nested_band_gas_fraction(gas, direction, (moments*direction).sum(dim=-1), fine,
                                                  fine_reconstruction=solver.tp.plic_reconstruction)
                regions = overlap_metrics(gas, gas, common, factor*solver.dx, factor*solver.dy)
                rows.append(dict(factor=factor, coarse_reconstruction=name, regions=regions))
    return dict(time_s=solver.time, fine_dx_m=solver.dx, fine_dy_m=solver.dy,
                fine_reconstruction=solver.tp.plic_reconstruction, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, default=64)
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--compare-bands", action="store_true", help="fit two parallel faces from the same gas areas and moments")
    args = parser.parse_args()
    if args.cpd <= 0 or any(f <= 0 or args.cpd % (8*f) for f in args.factors):
        parser.error("each coarse grid must have a positive multiple of eight cells per diameter")
    solver = make_hysing_solver(2, args.cpd, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True,
                                pressure_preconditioner="amg", exact_disc=True)
    advance(solver, 2.5)
    print(json.dumps(measure(solver, args.factors, compare_bands=args.compare_bands), indent=2, allow_nan=False))
