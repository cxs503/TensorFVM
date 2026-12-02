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


class DonorBandBudget:
    """Gas exchange in the two strips immediately above the measured return faces."""

    names = ("lower", "upper", "wall_side", "centre_side")

    def __init__(self, solver):
        dx, dy = solver.dx, solver.dy

        def face(x, h):
            index = round(x / h)
            if not math.isclose(index*h, x, abs_tol=1.e-14, rel_tol=0.):
                raise ValueError("donor band edges must coincide with mesh faces")
            return index

        self.left = slice(face(.125, dx), face(.25, dx))
        self.right = slice(face(.75, dx), face(.875, dx))
        self.rows = slice(face(SKIRT_CUT_M, dy), face(SKIRT_CUT_M+.125, dy))
        self.area = dx*dy
        self.initial = self.inventory(1.-solver.alpha)
        self.incoming = solver.alpha.new_zeros(4)
        self.outgoing = solver.alpha.new_zeros(4)
        self.correction = 0.

    def inventory(self, field):
        return float(field[self.rows, self.left].sum() + field[self.rows, self.right].sum()) * self.area

    def observe(self, ledger):
        x, y = ledger["gas_flux_x"], ledger["gas_flux_y"]
        rows, left, right = self.rows, self.left, self.right
        # Orient each face into the box. Split by direction before summing.
        faces = (torch.cat((y[rows.start, left], y[rows.start, right])),
                 -torch.cat((y[rows.stop, left], y[rows.stop, right])),
                 torch.cat((x[rows, left.start], -x[rows, right.stop])),
                 torch.cat((-x[rows, left.stop], x[rows, right.start])))
        self.incoming += torch.stack([f.clamp_min(0.).sum() for f in faces]) * self.area
        self.outgoing += torch.stack([(-f).clamp_min(0.).sum() for f in faces]) * self.area
        self.correction += self.inventory(ledger["gas_bounds_change"] + ledger["gas_compression"])

    def result(self, alpha):
        final = self.inventory(1.-alpha)
        residual = final - self.initial - float((self.incoming-self.outgoing).sum()) - self.correction
        return dict(initial_m2=self.initial, final_m2=final, correction_m2=self.correction,
                    incoming_m2=dict(zip(self.names, self.incoming.tolist())),
                    outgoing_m2=dict(zip(self.names, self.outgoing.tolist())), residual_m2=residual)


def window(solver, end, *, donor_band=False):
    start = solver.time
    row = round(SKIRT_CUT_M/solver.dy)
    if row*solver.dy != SKIRT_CUT_M:
        raise ValueError("the observation plane must lie on a mesh face")
    band = DonorBandBudget(solver) if donor_band else None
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
        if band is not None:
            band.observe(ledger)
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
    result = dict(start_s=start, end_s=solver.time, steps=steps, initial_gas_below_cut_m2=initial,
                final_gas_below_cut_m2=final, net_upward_gas_m2=net, cell_correction_m2=corrections,
                budget_residual_m2=final-initial+net-corrections, face_columns=columns)
    if band is not None:
        result["donor_band"] = band.result(solver.alpha)
    return result


def measure(cpd, factors, *, donor_band=False):
    nominal = make_hysing_solver(2, cpd, "plic", mass_momentum=True, conservative_stress=True,
                                 harmonic_vertex=True, record_plic_fluxes=True)
    prefix = window(nominal, 1., donor_band=donor_band)
    branches = []
    for factor in factors:
        solver = copy.deepcopy(nominal)
        solver.tp.sigma = solver.props.sigma = nominal.tp.sigma*factor
        windows = [window(solver, end, donor_band=donor_band) for end in (1.5, 2., 2.5, 3.)]
        branches.append(dict(sigma_factor=factor, sigma_N_m=solver.props.sigma, windows=windows))
    return dict(cells_per_diameter=cpd, dx_m=nominal.dx, switch_time_s=1.,
                nominal_sigma_N_m=nominal.tp.sigma, prefix=prefix, branches=branches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpd", nargs="+", type=int, choices=(8, 16, 32), default=[16])
    parser.add_argument("--factors", nargs="+", type=float, default=[.5, 1., 1.5])
    parser.add_argument("--donor-band", action="store_true", help="record all gas transfers into and out of the two upstream strips")
    args = parser.parse_args()
    if any(not math.isfinite(f) or f < 0. for f in args.factors):
        parser.error("surface tension factors must be finite and nonnegative")
    print(json.dumps([measure(n, args.factors, donor_band=args.donor_band) for n in args.cpd], indent=2, allow_nan=False))
