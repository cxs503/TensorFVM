#!/usr/bin/env python3
"""Diagnostic D: mesh-only y+ audit for a spec-sized grid (256x64, stretch 12).

The spec asks for >=200 cells along the surface and first-cell y+ <= 1.
This script builds the 256x64 C-grid (no solve), measures the actual first
cell-centre wall distances on the airfoil, and converts them to y+ using the
flat-plate estimate u_tau = sqrt(Cf/2)*U_inf with Cf ~ 0.003 at Re=6e6
(cross-checked in-run against the linear-law y+ of diagnostic B).
Writes results/diagD_mesh_yplus.json.
"""
import json
from pathlib import Path

import torch

from tensorfvm.solver import SimpleSolver, SolverConfig

torch.set_num_threads(8)

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

cfg = SolverConfig(
    mesh_type="c-grid", airfoil_code="0012", reynolds=6e6, angle_of_attack=10.0,
    nx=256, ny=64, length=20.0, height=16.0, airfoil_x=6.0, airfoil_y=8.0,
    density=1.225, inlet_velocity=1.0, turbulence_model="spalart-allmaras",
    max_iterations=1, tolerance=1e-6, outer_boundary="channel", device="cpu",
    body_fitted_stretching=12.0,
)
sol = SimpleSolver(cfg)
mesh = sol.mesh
mask = mesh.masks["airfoil"]
centers = mesh.face_centers[mask]
owners = sol.o[mask]
cc = sol.collocation_points.reshape(-1, 2)[owners]
d = torch.linalg.vector_norm(cc - centers, dim=-1)

nu = cfg.viscosity / cfg.density          # 2.0417e-07 m^2/s
u_tau = 0.0387                            # sqrt(Cf/2), Cf ~ 0.003 flat plate
yplus = d * u_tau / nu

payload = {
    "config": {"nx": 256, "ny": 64, "cells": 256 * 64, "stretch": 12.0,
               "surface_faces": int(mask.sum())},
    "first_cell_distance": {
        "min": float(d.min()), "max": float(d.max()), "mean": float(d.mean())},
    "surface_face_length": {
        "min": float(mesh.face_lengths[mask].min()),
        "max": float(mesh.face_lengths[mask].max()),
        "mean": float(mesh.face_lengths[mask].mean())},
    "yplus_estimate_u_tau_0.0387": {
        "min": float(yplus.min()), "max": float(yplus.max()),
        "mean": float(yplus.mean()),
        "note": "u_tau=sqrt(Cf/2)*U_inf with Cf=0.003 (flat plate, Re=6e6); "
                "spec requires y+ <= 1 on the whole surface"},
    "spec_compliance": {
        "surface_cells_ge_200": int(mask.sum()) >= 200,
        "cells_in_1e5_5e5": 1e5 <= 256 * 64 <= 5e5,
        "yplus_le_1_everywhere": bool(yplus.max() <= 1.0),
    },
}
(OUT / "diagD_mesh_yplus.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload["yplus_estimate_u_tau_0.0387"], indent=2))
print(json.dumps(payload["spec_compliance"], indent=2))
