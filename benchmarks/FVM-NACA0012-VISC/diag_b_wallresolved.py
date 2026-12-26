#!/usr/bin/env python3
"""Diagnostic B: wall-resolved attempt (128x64, stretch 12, SA, 6 it).

The spec grid needs first-cell y+ <= 1.  stretch=12 puts the first cell at
y ~ 3.6e-6..8.5e-6 (y+ ~ 0.7..1.6) on this domain.  This diagnostic records
the momentum-residual growth that makes that configuration unusable.
Writes results/diagB_128x64_stretch12.json.
"""
import json
import time
from pathlib import Path

import torch

from tensorfvm.solver import SimpleSolver, SolverConfig

torch.set_num_threads(8)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
cfg = SolverConfig(
    mesh_type="c-grid", airfoil_code="0012", reynolds=6e6, angle_of_attack=10.0,
    nx=128, ny=64, length=20.0, height=16.0, airfoil_x=6.0, airfoil_y=8.0,
    density=1.225, inlet_velocity=1.0, turbulence_model="spalart-allmaras",
    velocity_relaxation=0.5, pressure_relaxation=0.3, turbulence_relaxation=0.5,
    pseudo_time_step=None, max_iterations=6, tolerance=1e-6,
    outer_boundary="channel", device="cpu", body_fitted_stretching=12.0,
)
sol = SimpleSolver(cfg)
result = sol.solve()
elapsed = time.time() - t0

stats = sol.wall_resolution_stats() or {}
payload = {
    "config": {
        "nx": 128, "ny": 64, "cells": 128 * 64, "stretch": 12.0,
        "turbulence_model": "spalart-allmaras", "alpha_deg": 10.0,
        "Re": 6e6, "velocity_relaxation": 0.5, "pressure_relaxation": 0.3,
        "turbulence_relaxation": 0.5, "pseudo_time_step": None,
        "iterations": len(result.history), "wall_clock_s": round(elapsed, 1),
    },
    "converged": result.converged,
    "aerodynamic_coefficients": result.aerodynamic_coefficients,
    "yplus_stats": stats,
    "history": [
        {"iteration": h["iteration"], "momentum": h["momentum"],
         "continuity": h["continuity"], "velocity_change": h["velocity_change"],
         "turbulence": h.get("turbulence")}
        for h in result.history
    ],
}
(OUT / "diagB_128x64_stretch12.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("B done", elapsed, result.aerodynamic_coefficients)
