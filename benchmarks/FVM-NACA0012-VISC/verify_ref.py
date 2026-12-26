#!/usr/bin/env python3
"""Verify the benchmark reference values against the NASA TMR data files.

Step 0 of the mission: check the designed reference values (Cl=1.08,
Cd=0.0065, source "A2FD Adams et al. 2007") against accessible literature.
The NASA Turbulence Modeling Resource (TMR) NACA0012 validation case is the
recognised authority for 2D RANS force coefficients at Re=6e6, alpha=10 deg.

Inputs (fetched from the TMR community mirror tmbwg.github.io, saved under
results/refs/):
  * cfl3d_sa_clcd.dat   - CFL3D SA-model force sweep on the 897x257 grid
  * ladson_exp_clcd.dat - Ladson (NASA TM 4074, 1988) tripped experiment, Re=6e6

Writes results/ref_check.json with the verified reference values.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFS = HERE / "results" / "refs"


def parse_clcd(path):
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        except ValueError:
            continue
    return rows


cfl3d = parse_clcd(REFS / "cfl3d_sa_clcd.dat")
ladson = parse_clcd(REFS / "ladson_exp_clcd.dat")

cfl3d_10 = min(cfl3d, key=lambda r: abs(r[0] - 10.0))
ladson_10 = min(ladson, key=lambda r: abs(r[0] - 10.0))

codes = {  # TMR naca0012_val_sa.html summary table (alpha=10 deg column)
    "CFL3D": (1.0909, 0.01231),
    "FUN3D": (1.0983, 0.01242),
    "NTS": (1.0891, 0.01243),
    "JOE": (1.0918, 0.01245),
    "SUMB": (1.0904, 0.01233),
    "TURNS": (1.1000, 0.01230),
    "GGNS": (1.0941, 0.01225),
}
cl_mean = sum(v[0] for v in codes.values()) / len(codes)
cd_mean = sum(v[1] for v in codes.values()) / len(codes)

out = {
    "designed_ref": {"Cl": 1.08, "Cd": 0.0065,
                     "source": "A2FD (Adams et al. 2007) - NOT verifiable: "
                               "no such 2D RANS NACA0012 Re=6e6 alpha=10 benchmark "
                               "found in TMR/CFL3D/SU2 literature or mirrors"},
    "verified_ref": {
        "Cl": cfl3d_10[1],
        "Cd": cfl3d_10[2],
        "source": "NASA Turbulence Modeling Resource, 2D NACA0012 validation case, "
                  "SA model, CFL3D on the 897x257 grid, Re=6e6, M=0.15, alpha=10 deg "
                  "(tmbwg.github.io/turbmodels/naca0012_val_sa.html; "
                  "seven-code spread: Cl 1.0891-1.1000, Cd 0.01225-0.01245)",
    },
    "tmr_seven_code_mean_alpha10": {"Cl": cl_mean, "Cd": cd_mean},
    "experiment_ladson_tripped_re6e6": {
        "alpha_deg": ladson_10[0], "Cl": ladson_10[1], "Cd": ladson_10[2],
        "source": "Ladson, NASA TM 4074 (1988), tripped, Re=6e6 (TMR data file)"},
    "correction": {
        "Cl": {"from": 1.08, "to": cfl3d_10[1],
               "note": "designed 1.08 lies just below the seven-code band "
                       "[1.0891, 1.1000]; corrected to the CFL3D value"},
        "Cd": {"from": 0.0065, "to": cfl3d_10[2],
               "note": "designed 0.0065 is the alpha=0 deg drag level "
                       "(CFL3D SA alpha=0: 0.00819; tripped experiment Cd0 ~0.0087); "
                       "at alpha=10 deg the fully turbulent RANS drag is ~0.0123"},
    },
}
(HERE / "results" / "ref_check.json").write_text(json.dumps(out, indent=2) + "\n",
                                                 encoding="utf-8")
print(json.dumps(out["verified_ref"], indent=2))
print(json.dumps(out["correction"], indent=2))
