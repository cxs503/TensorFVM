"""Localize descending gas transport and branch the Case 2 surface tension at one second."""
import argparse
import copy
import json
import math

import torch

from tensorfvm.twophase_gap.hysing_gate import gas_inventory_below

if __package__:
    from .extract_hysing_shape_reference import SKIRT_CUT_M
    from .verify_hysing_units import make_hysing_solver
else:
    from extract_hysing_shape_reference import SKIRT_CUT_M
    from verify_hysing_units import make_hysing_solver


def face_transfers(velocity, gas_flux, gas_donor, dt, dx, dy):
    """Positive downward areas per face for mixture, donor prediction and actual gas."""
    descending = velocity < 0.
    mixture = velocity.clamp_max(0.).neg()*(dx*dt)
    gas = torch.where(descending, -gas_flux*(dx*dy), 0.)
    return torch.stack((mixture, mixture*gas_donor, gas))


def downward_donor(gas_before, ledger, row):
    """Return northern donor fractions at the instant the y sweep begins."""
    if ledger["first_axis"] == 1:
        return 1. - ledger["first_sweep_alpha"][row]
    return gas_before


def window(solver, end):
    start = solver.time
    row = round(SKIRT_CUT_M/solver.dy)
    if row*solver.dy != SKIRT_CUT_M:
        raise ValueError("the observation plane must lie on a mesh face")
    totals = solver.alpha.new_zeros((3, solver.nx))
    initial = gas_inventory_below(solver.alpha, solver.dx, solver.dy, SKIRT_CUT_M)["gas_below_cut_m2"]
    corrections = net = 0.
    steps = 0
    while solver.time < end:
        dt = min(end-solver.time, solver.stable_time_step())
        # Phase-first mass transport uses the previous projected velocity.
        velocity = solver.v[row].clone()
        gas_before = 1.-solver.alpha[row]
        solver.step(dt)
        ledger = solver.plic_flux_ledger
        flux = ledger["gas_flux_y"][row]
        # On a negative-y face the donor is the adjacent northern cell.
        gas_donor = downward_donor(gas_before, ledger, row)
        totals += face_transfers(velocity, flux, gas_donor, dt, solver.dx, solver.dy)
        cell_area = solver.dx*solver.dy
        net += float(flux.sum())*cell_area
        corrections += float((ledger["gas_bounds_change"][:row]+ledger["gas_compression"][:row]).sum())*cell_area
        steps += 1
    final = gas_inventory_below(solver.alpha, solver.dx, solver.dy, SKIRT_CUT_M)["gas_below_cut_m2"]
    columns = dict(zip(("downward_mixture_m2", "donor_gas_estimate_m2", "downward_gas_m2"), totals.tolist()))
    return dict(start_s=start, end_s=solver.time, steps=steps, initial_gas_below_cut_m2=initial,
                final_gas_below_cut_m2=final, net_upward_gas_m2=net, cell_correction_m2=corrections,
                budget_residual_m2=final-initial+net-corrections, face_columns=columns)


def measure(cpd, factors):
    nominal = make_hysing_solver(2, cpd, "plic", mass_momentum=True, conservative_stress=True,
                                 harmonic_vertex=True, record_plic_fluxes=True)
    prefix = window(nominal, 1.)
    branches = []
    for factor in factors:
        solver = copy.deepcopy(nominal)
        solver.tp.sigma = solver.props.sigma = nominal.tp.sigma*factor
        windows = [window(solver, end) for end in (1.5, 2., 2.5, 3.)]
        branches.append(dict(sigma_factor=factor, sigma_N_m=solver.props.sigma, windows=windows))
    return dict(cells_per_diameter=cpd, dx_m=nominal.dx, switch_time_s=1.,
                nominal_sigma_N_m=nominal.tp.sigma, prefix=prefix, branches=branches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(8, 16, 32), default=[16])
    parser.add_argument("--factors", nargs="+", type=float, default=[.5, 1., 1.5])
    args = parser.parse_args()
    if any(not math.isfinite(f) or f < 0. for f in args.factors):
        parser.error("surface tension factors must be finite and nonnegative")
    print(json.dumps([measure(n, args.factors) for n in args.cpd], indent=2, allow_nan=False))
