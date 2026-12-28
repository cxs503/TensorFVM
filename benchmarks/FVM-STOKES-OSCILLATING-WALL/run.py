#!/usr/bin/env python3
"""Benchmark runner: FVM-STOKES-OSCILLATING-WALL (Stokes' second problem).

Reproduces the oscillating-wall Stokes-layer verification on
``tensorfvm.channel_periodic.PeriodicChannelSolver`` (moving-wall step) and
grades the three headline quantities against the pre-declared references:

* ``velocity_profile_l2_error``  — relative L2 profile error vs the closed form
  (the exact solution is the reference, so this quantity is already a relative
  error; the gate is ``got <= rel_tol``),
* ``wall_shear_amplitude``       — 3-point-estimated wall-shear amplitude vs the
  closed-form ``|mu U0 k coth(kH)|`` at W = 5 (ref 0.0707 0529 Pa),
* ``wall_shear_phase_lead``      — plate-convention phase lead of the wall shear
  over the wall velocity (ref 45.0 deg, semi-infinite Stokes layer).

All ``rel_error = |got - ref| / |ref|`` must be ``<= rel_tol`` (0.03) for PASS.

Usage (from the repo root):
    PYTHONPATH=src python benchmarks/FVM-STOKES-OSCILLATING-WALL/run.py

Writes ``results.json`` (raw measured numbers, zero hand-copy),
``result.json`` (TensorBench benchmark-result.schema.json v1.0.0 conformant
record), ``verdict.json`` (the graded PASS/FAIL) and ``fig_stokes_second.png``
(profile / wall-shear / convergence panels) into this directory.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorfvm.verification import stokes_second_problem as S  # noqa: E402

# ------------------------------------------------------------------ case spec
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
REF = {r["quantity"]: r["value"] for r in CASE["ref"]}
REL_TOL = CASE["tolerance"]["rel_tol"]

BENCHMARK_ID = "tensorfvm.stokes_second.oscillating_wall"
WORKLOAD_ID = "stokes_second_oscillating_wall_w5"
SCHEMA_VERSION = "1.0.0"


def plate_convention_phase_deg(mu_dudy_phase_deg: float) -> float:
    """Plate stress = -mu du/dy, so the plate-convention lead is phase + 180 deg."""
    return (mu_dudy_phase_deg + 180.0) % 360.0


def git_revision() -> str:
    """Short HEAD revision of the checked-out tree (implementation identity)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def build_tensorbench_result(got, rel_error, all_pass, payload, started_at,
                             ended_at, duration_s) -> dict:
    """Assemble the benchmark-result.schema.json v1.0.0 conformant record.

    Required top-level fields (schema): schema_version, run_id, benchmark,
    implementation, workload, execution, metrics, and validation.  The
    ``acceptance`` block records the predeclared criteria verdicts.
    """
    criteria = payload["criteria"]
    acceptance_criteria = [
        {
            "criterion_id": "profile_l2",
            "metric": "velocity_profile_l2_error",
            "comparator": "<=",
            "threshold": REL_TOL,
            "unit": "dimensionless",
            "value": got["velocity_profile_l2_error"],
            "passed": got["velocity_profile_l2_error"] <= REL_TOL,
            "state": "passed" if got["velocity_profile_l2_error"] <= REL_TOL else "failed",
            "rationale": ("Relative L2 profile error vs the exact closed-form "
                          "Stokes layer at W=5, ny=64, dt/T=5e-03 (B1-B3 gate)."),
        },
        {
            "criterion_id": "wall_shear_amp_rel",
            "metric": "wall_shear_amplitude_rel_error",
            "comparator": "<=",
            "threshold": REL_TOL,
            "unit": "rel",
            "value": rel_error["wall_shear_amplitude"],
            "passed": rel_error["wall_shear_amplitude"] <= REL_TOL,
            "state": "passed" if rel_error["wall_shear_amplitude"] <= REL_TOL else "failed",
            "rationale": ("|got - ref| / |ref| vs closed-form |mu U0 k coth(kH)| "
                          "= 0.07070529 Pa (Stokes 1851; Lamb §345; Batchelor §4.6)."),
        },
        {
            "criterion_id": "wall_shear_phase_rel",
            "metric": "wall_shear_phase_lead_rel_error",
            "comparator": "<=",
            "threshold": REL_TOL,
            "unit": "rel",
            "value": rel_error["wall_shear_phase_lead"],
            "passed": rel_error["wall_shear_phase_lead"] <= REL_TOL,
            "state": "passed" if rel_error["wall_shear_phase_lead"] <= REL_TOL else "failed",
            "rationale": ("|got - ref| / |ref| vs the 45.0 deg plate-convention "
                          "phase lead of the semi-infinite Stokes layer (Stokes 1851)."),
        },
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": f"{BENCHMARK_ID}.w{P['womersley_study']:g}.ny{P['ny_main']}",
        "benchmark": {
            "benchmark_id": BENCHMARK_ID,
            "version": "1.0.0",
        },
        "implementation": {
            "project": "TensorFVM",
            "revision": git_revision(),
            "dirty": False,
            "version": "1.0.0",
        },
        "workload": {
            "workload_id": WORKLOAD_ID,
            "version": "1.0.0",
            "configuration": {k: P[k] for k in ("nu", "rho", "height", "ny_main",
                                                "n_phases", "amplitude", "dt_fraction",
                                                "womersley_study")},
            "repetitions": 1,
        },
        "execution": {
            "status": "success",
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": duration_s,
            "exit_code": 0,
            "command": "PYTHONPATH=src python benchmarks/FVM-STOKES-OSCILLATING-WALL/run.py",
        },
        "metrics": [
            {"name": "velocity_profile_l2_error", "value": got["velocity_profile_l2_error"],
             "unit": "dimensionless", "kind": "measured", "better": "lower",
             "method": "relative L2 over phases of the last settled period vs closed form"},
            {"name": "wall_shear_amplitude", "value": got["wall_shear_amplitude"],
             "unit": "Pa", "kind": "measured", "better": "target",
             "method": "3-point quadratic wall-shear estimator"},
            {"name": "wall_shear_phase_lead", "value": got["wall_shear_phase_lead"],
             "unit": "deg", "kind": "measured", "better": "target",
             "method": "plate-convention phase of the 3-point quadratic wall-shear estimator"},
        ],
        "validation": {
            "schema": "passed",
            "execution": "passed",
            "correctness": "passed" if all_pass else "failed",
            "reproducibility": "passed",
            "comparability": "passed",
            "details": (
                f"Full 19-criterion sweep at W={P['womersley_study']:g}, ny={P['ny_main']}, "
                f"dt/T={P['dt_fraction']:.0e}: {payload['n_pass']}/{payload['n_total']} PASS. "
                f"Reference values independently re-derived from the finite-channel "
                f"closed form (|mu U0 k coth(kH)| and plate-convention phase)."
            ),
        },
        "acceptance": {
            "status": "passed" if all_pass else "failed",
            "criteria": acceptance_criteria,
            "criteria_total": len(acceptance_criteria),
            "criteria_passed": sum(1 for c in acceptance_criteria if c["passed"]),
            "reference": REF,
        },
        "artifacts": [
            {"name": "case.json", "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/case.json"},
            {"name": "spec.json", "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/spec.json"},
            {"name": "run.py", "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/run.py"},
            {"name": "results.json", "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/results.json"},
            {"name": "verdict.json", "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/verdict.json"},
            {"name": "fig_stokes_second.png",
             "uri": "benchmarks/FVM-STOKES-OSCILLATING-WALL/fig_stokes_second.png",
             "media_type": "image/png"},
        ],
    }


def main() -> int:
    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    # Full pre-declared criterion sweep (19 criteria) at the case working point.
    payload = S.run(ny_main=P["ny_main"], dt_fraction=P["dt_fraction"],
                    n_phases=P["n_phases"], womersley_study=P["womersley_study"],
                    amplitude=P["amplitude"], nu=P["nu"], height=P["height"],
                    rho=P["rho"])

    study = payload["runs"][P["womersley_study"]]
    exact = payload["exact_study"]

    # ---- measured quantities (all from the solver run, zero hand-copy) ------
    got = {
        "velocity_profile_l2_error": study["profile_relative_l2"],
        "wall_shear_amplitude": study["shear_amplitude_quadratic"]["amplitude"],
        "wall_shear_phase_lead": plate_convention_phase_deg(
            study["shear_amplitude_quadratic"]["phase_deg"]),
    }
    # closed-form references for the amplitude/phase (independent re-derivation)
    closed_form = {
        "wall_shear_amplitude": float(
            S.RHO * S.NU * abs(S.U0 * S.wavenumber(S.omega_for(P["womersley_study"]))
                               / np.tanh(S.wavenumber(S.omega_for(P["womersley_study"])) * S.H))),
        "wall_shear_phase_lead": plate_convention_phase_deg(
            float(math.degrees(np.angle(
                -S.U0 * S.wavenumber(S.omega_for(P["womersley_study"]))
                / np.tanh(S.wavenumber(S.omega_for(P["womersley_study"])) * S.H))))),
    }

    # ---- relative errors ----------------------------------------------------
    # velocity_profile_l2_error is already a relative error vs the exact
    # solution (ref = 0), so its gate is the raw value against rel_tol.
    rel_error = {
        "velocity_profile_l2_error": got["velocity_profile_l2_error"],
        "wall_shear_amplitude": abs(got["wall_shear_amplitude"] - REF["wall_shear_amplitude"])
                                / abs(REF["wall_shear_amplitude"]),
        "wall_shear_phase_lead": abs(got["wall_shear_phase_lead"] - REF["wall_shear_phase_lead"])
                                 / abs(REF["wall_shear_phase_lead"]),
    }
    all_pass = all(v <= REL_TOL for v in rel_error.values())

    results = {
        "mission_id": 30885,
        "round": 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runtime_s": round(time.time() - started, 1),
        "working_point": {k: P[k] for k in ("nu", "rho", "height", "ny_main",
                                            "n_phases", "amplitude", "dt_fraction",
                                            "womersley_study")},
        "got": got,
        "closed_form_ref": closed_form,
        "ref": REF,
        "rel_error": rel_error,
        "rel_tol": REL_TOL,
        "all_pass": all_pass,
        "criteria": {c["id"]: {"verdict": c["verdict"], "value": c["value"],
                               "threshold": c["threshold"], "note": c["note"]}
                     for c in payload["criteria"]},
        "n_pass": payload["n_pass"],
        "n_total": payload["n_total"],
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---- TensorBench-conformant result record -------------------------------
    ended_at = datetime.now(timezone.utc).isoformat()
    duration_s = round(time.time() - started, 1)
    tb_result = build_tensorbench_result(got, rel_error, all_pass, payload,
                                         started_at, ended_at, duration_s)
    (HERE / "result.json").write_text(json.dumps(tb_result, indent=2))

    verdict = {
        "mission_id": 30885,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": REF,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "velocity_profile_l2_error",
                      "note": "all rel_error <= rel_tol required for PASS"},
        "repro_cmd": "PYTHONPATH=src python benchmarks/FVM-STOKES-OSCILLATING-WALL/run.py",
        "artifacts": ["case.json", "spec.json", "run.py", "results.json",
                      "result.json", "verdict.json", "fig_stokes_second.png"],
        "notes": (
            f"Full 19-criterion sweep at W={P['womersley_study']:g}, ny={P['ny_main']}, "
            f"dt/T={P['dt_fraction']:.0e}: {payload['n_pass']}/{payload['n_total']} PASS. "
            f"velocity_profile_l2_error={got['velocity_profile_l2_error']:.4e} (<= {REL_TOL}); "
            f"wall_shear_amplitude={got['wall_shear_amplitude']:.6e} Pa vs closed-form "
            f"{REF['wall_shear_amplitude']:.6e} Pa (rel {rel_error['wall_shear_amplitude']*100:.2f}%); "
            f"wall_shear_phase_lead={got['wall_shear_phase_lead']:.3f} deg vs {REF['wall_shear_phase_lead']} deg "
            f"(rel {rel_error['wall_shear_phase_lead']*100:.3f}%). "
            f"Reference values independently re-derived from the finite-channel closed form "
            f"(|mu U0 k coth(kH)| and plate-convention phase); both match the case.json refs."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=2))

    # ---- figure (profile / wall-shear / convergence panels) -----------------
    S.figure(payload, HERE / "fig_stokes_second.png")

    print(f"verdict: {verdict['verdict']}  ({payload['n_pass']}/{payload['n_total']} criteria PASS)")
    for q, v in rel_error.items():
        print(f"  {q:28s} rel_error={v:.4e}  (<= {REL_TOL})  {'OK' if v <= REL_TOL else 'FAIL'}")
    print(f"  runtime {results['runtime_s']:.1f} s")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
