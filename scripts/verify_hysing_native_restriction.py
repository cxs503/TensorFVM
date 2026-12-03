"""Quantify geometric loss at fixed gas volume in a Hysing fine-grid snapshot."""
import argparse
import json

from tensorfvm.vof_plic import nested_common_gas_fraction, reconstruct_gas_moments, restrict_centered_moments
from verify_hysing_geometric_overlap import advance, overlap_metrics
from verify_hysing_units import make_hysing_solver


def measure(solver, factors):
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
    return dict(time_s=solver.time, fine_dx_m=solver.dx, fine_dy_m=solver.dy,
                fine_reconstruction=solver.tp.plic_reconstruction, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", type=int, default=64)
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 4, 8])
    args = parser.parse_args()
    if args.cpd <= 0 or any(f <= 0 or args.cpd % (8*f) for f in args.factors):
        parser.error("each coarse grid must have a positive multiple of eight cells per diameter")
    solver = make_hysing_solver(2, args.cpd, "plic", mass_momentum=True, conservative_stress=True,
                                harmonic_vertex=True, record_plic_fluxes=True,
                                pressure_preconditioner="amg", exact_disc=True)
    advance(solver, 2.5)
    print(json.dumps(measure(solver, args.factors), indent=2, allow_nan=False))
