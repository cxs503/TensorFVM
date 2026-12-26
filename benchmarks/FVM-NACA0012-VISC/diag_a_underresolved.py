#!/usr/bin/env python3
"""Diagnostic A: stable under-resolved baseline (64x32, stretch 2.5, SA, 140 it).

Writes results/diagA_64x32_stretch2.5.json.  This configuration runs stably
but the first-cell y+ sits in the wall-function regime (60..500), far above
the y+<=1 the benchmark spec requires, so the boundary layer is unresolved.
"""
import json
import sys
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
    nx=64, ny=32, length=20.0, height=16.0, airfoil_x=6.0, airfoil_y=8.0,
    density=1.225, inlet_velocity=1.0, turbulence_model="spalart-allmaras",
    velocity_relaxation=0.5, pressure_relaxation=0.3, turbulence_relaxation=0.2,
    pseudo_time_step=None, max_iterations=140, tolerance=1e-6,
    outer_boundary="channel", device="cpu", body_fitted_stretching=2.5,
)
sol = SimpleSolver(cfg)
force_history = []
for _ in range(140):
    sol.step()
    coeffs = sol._aerodynamic_coefficients()
    if coeffs is not None:
        force_history.append({"iteration": len(sol.history),
                              "cl": coeffs["lift"], "cd": coeffs["drag"]})
elapsed = time.time() - t0
result = sol.solve()  # no-op: already stepped; keeps the result object API
result.aerodynamic_coefficients = coeffs

stats = sol.wall_resolution_stats() or {}
payload = {
    "config": {
        "nx": 64, "ny": 32, "cells": 64 * 32, "stretch": 2.5,
        "turbulence_model": "spalart-allmaras", "alpha_deg": 10.0,
        "Re": 6e6, "velocity_relaxation": 0.5, "pressure_relaxation": 0.3,
        "turbulence_relaxation": 0.2, "pseudo_time_step": None,
        "iterations": len(result.history), "wall_clock_s": round(elapsed, 1),
    },
    "converged": result.converged,
    "aerodynamic_coefficients": result.aerodynamic_coefficients,
    "yplus_stats": stats,
    "history_every_20th": [
        {"iteration": h["iteration"], "momentum": h["momentum"],
         "continuity": h["continuity"], "turbulence": h.get("turbulence")}
        for h in result.history[::20]
    ],
    "force_history": force_history,
}
(OUT / "diagA_64x32_stretch2.5.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("A done", elapsed, result.aerodynamic_coefficients)
