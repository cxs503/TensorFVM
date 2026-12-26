#!/usr/bin/env python3
"""Merge diagnostics A/B/D into one diagnostics.json and compute verdict numbers.

Zero-hand-copy: every number in verdict.json flows from the JSON files the
diagnostic runs wrote.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

a = json.loads((RES / "diagA_64x32_stretch2.5.json").read_text())
b = json.loads((RES / "diagB_128x64_stretch12.json").read_text())
d = json.loads((RES / "diagD_mesh_yplus.json").read_text())

ref_check = json.loads((RES / "ref_check.json").read_text())
REF = {"Cl": ref_check["verified_ref"]["Cl"], "Cd": ref_check["verified_ref"]["Cd"]}
REF_DESIGNED = ref_check["designed_ref"]
REL_TOL = 0.05

got = {
    "Cl": a["aerodynamic_coefficients"]["lift"],
    "Cd": a["aerodynamic_coefficients"]["drag"],
}
rel_error = {k: abs(got[k] - REF[k]) / abs(REF[k]) for k in REF}

diagnostics = {
    "ref_designed": REF_DESIGNED,
    "ref_verified": REF,
    "ref_check": ref_check,
    "rel_tol": REL_TOL,
    "got_stable_underresolved": got,
    "rel_error_stable_underresolved": rel_error,
    "diagA": {
        "config": a["config"],
        "converged": a["converged"],
        "yplus_stats": a["yplus_stats"],
        "force_history_tail": a["force_history"][-3:],
    },
    "diagB": {
        "config": b["config"],
        "momentum_residual": [h["momentum"] for h in b["history"]],
        "growth_per_iteration": [
            b["history"][i + 1]["momentum"] / b["history"][i]["momentum"]
            for i in range(len(b["history"]) - 1)
        ],
        "yplus_stats_inrun": b["yplus_stats"],
    },
    "diagD": d,
    "verdict_computation": {
        "all_within_tol": all(e <= REL_TOL for e in rel_error.values()),
        "Cl_error": rel_error["Cl"],
        "Cd_error": rel_error["Cd"],
    },
}
(RES / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n",
                                      encoding="utf-8")
print(json.dumps(diagnostics["verdict_computation"], indent=2))
print("momentum growth per iter (diagB):",
      [f"{g:.1f}x" for g in diagnostics["diagB"]["growth_per_iteration"]])
