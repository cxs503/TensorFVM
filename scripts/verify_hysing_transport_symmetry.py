"""Isolate whole-domain stencil effects in half-tank Hysing transport."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from tensorfvm.material_momentum import phase_increment
from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.twophase_gap.hysing_standard import reflect_hysing_half_fields

if __package__:
    from .verify_hysing_symmetry_domain import compare, run
else:
    from verify_hysing_symmetry_domain import compare, run


class MirroredPhase(TwoPhaseSolver):
    """Evaluate only the split PLIC sweeps on a reflected tank."""

    def _advect_vof(self, dt):
        if not hasattr(self, "_full_tank"):
            mesh = replace(self.config, nx=2 * self.nx, length=2 * self.config.length)
            self._full_tank = TwoPhaseSolver(mesh, self.tp)
        full = self._full_tank
        alpha, full.u, full.v = reflect_hysing_half_fields(self.alpha, self.u, self.v)
        full.set_alpha(alpha)
        full._plic_sweeps = self._plic_sweeps
        full.plic_flux_ledger.clear()
        full._advect_vof(dt)
        self._plic_sweeps = full._plic_sweeps
        self.set_alpha(full.alpha[:, :self.nx].contiguous())
        self.plic_flux_ledger.clear()
        for key, value in full.plic_flux_ledger.items():
            if isinstance(value, torch.Tensor):
                width = self.nx + int(value.shape[1] == full.nx + 1)
                value = value[:, :width].contiguous()
            self.plic_flux_ledger[key] = value
        self.plic_diagnostics = full.plic_diagnostics


class MirroredMomentum(TwoPhaseSolver):
    """Evaluate only material momentum transfer on reflected MAC fields."""

    def _plic_momentum_increment(self, u, v, dt, rho_u, rho_v):
        if self.tp.momentum_advection_scheme != "plic_material_fct" or self.tp.directional_plic_momentum:
            raise ValueError("This benchmark assumes non-directional PLIC material momentum.")
        ledger = self.plic_flux_ledger
        old, full_u, full_v = reflect_hysing_half_fields(ledger["old_gas_fraction"], u, v)
        new, gx, gy = reflect_hysing_half_fields(
            1 - self.alpha, ledger["gas_flux_x"], ledger["gas_flux_y"]
        )
        carrier_u, carrier_v = self._material_carrier_velocity(u, v)
        _, lx, ly = reflect_hysing_half_fields(
            self.alpha, carrier_u * (dt / self.dx) - ledger["gas_flux_x"],
            carrier_v * (dt / self.dy) - ledger["gas_flux_y"]
        )
        args = (old, new, (gx, gy), (lx, ly), self.tp.rho_gas, self.tp.rho_liquid)
        options = dict(fraction_rms_floor=self.tp.material_fraction_rms_floor)
        du = phase_increment(full_u, 1, *args, **options)
        dv = phase_increment(full_v, 0, *args, **options)
        return du[:, :self.nx - 1], dv[:, :self.nx]


class MirroredBoth(MirroredPhase, MirroredMomentum):
    """Apply both controls during the same integration."""


SOLVERS = dict(native=TwoPhaseSolver, phase=MirroredPhase,
               momentum=MirroredMomentum, combined=MirroredBoth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", type=int, choices=(1, 2), required=True)
    parser.add_argument("--cpd", type=int, required=True)
    parser.add_argument("--control", choices=SOLVERS, required=True)
    parser.add_argument("--check-against", type=Path)
    args = parser.parse_args()
    result = run(args.directory, args.case, args.cpd, SOLVERS[args.control])
    if args.check_against:
        archive = json.loads(args.check_against.read_text())
        compare(result, archive[f"{args.case}/{args.cpd}/{args.control}"])
    print(json.dumps(result, indent=2, allow_nan=False))
