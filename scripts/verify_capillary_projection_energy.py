"""Budget the resolved energy of a pure-capillary wave across projection and phase transport."""
import argparse
from dataclasses import asdict
import json
import math

from tensorfvm.two_phase_solver import TwoPhaseSolver
from tensorfvm.vof_free_surface_verification import (
    CapillaryWaveConfig, _mac_kinetic_energy, _standing_wave, _standing_wave_initial_state,
    capillary_wave_frequency,
)


class EnergyAuditSolver(TwoPhaseSolver):
    """Observe kinetic energy at the boundaries of the velocity-first projection stages."""

    def __init__(self, grid, config):
        super().__init__(grid, config)
        self.budget = dict(predictor=0., pressure_corrector=0., phase_density=0.)

    def step(self, dt):
        self.start_kinetic = float(_mac_kinetic_energy(self, self.u, self.v))
        return super().step(dt)

    def _projection_pressure(self, u_star, v_star, dt):
        self.predicted_kinetic = float(_mac_kinetic_energy(self, u_star, v_star))
        return super()._projection_pressure(u_star, v_star, dt)

    def _advect_vof(self, dt):
        projected = float(_mac_kinetic_energy(self, self.u, self.v))
        super()._advect_vof(dt)
        final = float(_mac_kinetic_energy(self, self.u, self.v))
        self.budget["predictor"] += self.predicted_kinetic - self.start_kinetic
        self.budget["pressure_corrector"] += projected - self.predicted_kinetic
        self.budget["phase_density"] += final - projected


def measure(ny, inviscid, periods=3., method="amg"):
    viscosities = dict(nu=0., mu_gas=0.) if inviscid else {}
    cfg = CapillaryWaveConfig(nx=20, ny=ny, g=0., n_periods=periods, curvature="graph_height",
                              vof_scheme="plic", atmospheric_plic_compression=True,
                              right_angle_sidewalls=True, pressure_preconditioner=method, **viscosities)
    state = _standing_wave_initial_state(cfg, cfg.g, cfg.sigma, cfg.curvature, True, "plic", True,
                                         solver_type=EnergyAuditSolver)
    k = math.tau/cfg.wavelength
    omega = capillary_wave_frequency(cfg.g, k, cfg.h, cfg.sigma, cfg.rho_liquid)
    energy = []
    *_, steps, _ = _standing_wave(cfg, cfg.g, cfg.sigma, math.tau/omega, omega/k,
                                  initial_state=state, energy_history=energy)
    first, last = energy[0], energy[-1]
    budget = dict(state[0].budget, surface_change=last["surface_excess_J_m"]-first["surface_excess_J_m"])
    change = last["total_J_m"]-first["total_J_m"]
    return dict(config=asdict(cfg), steps=steps, initial_J_m=first["total_J_m"],
                final_J_m=last["total_J_m"], budget_J_m=budget, closure_J_m=sum(budget.values())-change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ny", type=int, nargs="+", default=[30, 120, 240])
    args = parser.parse_args()
    print(json.dumps([measure(ny, inviscid) for ny in args.ny for inviscid in (True, False)],
                     indent=2, allow_nan=False))
