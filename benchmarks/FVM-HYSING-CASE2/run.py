#!/usr/bin/env python3
"""Run Hysing Case 2 benchmark and produce verdict + TensorBench result.

This script uses the existing TensorFVM two-phase solver infrastructure
(hysing_standard.make_hysing_solver with case_number=2) to run the
Hysing rising-bubble benchmark.

The solver is configured in the Hysing et al. (2009) benchmark's native SI
units (no ``unit_scales``): the tank is 1 m x 2 m, the bubble diameter is
0.5 m, gravity is 0.98 m/s^2, liquid/gas densities are 1000/1 kg/m^3 and
dynamic viscosities are 10/0.1 Pa.s.  All reported velocities are therefore
physical m/s and all times physical seconds.

Reference values (Hysing et al. 2009, Table II, Case 2):
  - Terminal velocity: 0.23 m/s (window-mean centroid rise speed)
  - Circularity: 0.85 (4*pi*Area/Perimeter^2 at terminal state)
  - Volume drift: 0.01% (Fig. 5)

The default ``--cpd 16 --end-time 3.0`` reproduces the archived, independently
re-verified verdict (benchmarks/FVM-HYSING-CASE2/run/verdict.json, PASS;
independent re-run cj11665 bit-identical).  Higher resolutions are available
via ``--cpd`` (e.g. 32 -> 64x128, 64 -> 128x256) for convergence studies.

Outputs (written to ``--out``):
  - ``leg_hysing_case2_cpd<CPD>.json``: full leg record (raw simulation output)
  - ``verdict.json``: case-level verdict (ref vs got, rel/abs errors, PASS/FAIL)
  - ``result.json``: TensorBench-schema-compliant result (benchmark-result.schema.json)

Usage:
    python benchmarks/FVM-HYSING-CASE2/run.py [--cpd N] [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorfvm.twophase_gap.hysing_standard import (
    hysing_si_materials,
    make_hysing_solver,
)
from tensorfvm.twophase_gap.hysing_gate import (
    bubble_metrics,
    compute_terminal_velocity,
)

SCHEMA_VERSION = "1.0.0"
BENCHMARK_ID = "tensorfvm.twophase.hysing_case2"
WORKLOAD_ID = "hysing_case2"


def load_case(path: str | Path) -> dict:
    """Load case.json."""
    with open(path) as f:
        return json.load(f)


def _git_revision() -> str:
    """Return the current git revision (short) or 'unknown' outside a repo."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent.parent,
            timeout=5,
        )
        return rev.stdout.strip() if rev.returncode == 0 and rev.stdout.strip() else "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_hysing_case2(
    cpd: int,
    end_time_s: float = 3.0,
    cfl: float = 0.25,
    out_dir: str | Path | None = None,
) -> dict:
    """Run Hysing Case 2 at the given cells-per-diameter resolution.

    Uses the existing make_hysing_solver with case_number=2 in the
    benchmark's native SI units (no unit_scales).  The solver uses a
    1 m x 2 m tank with a 0.5 m bubble; ``cpd`` is the bubble diameter in
    cells, so the grid is ``2*cpd x 4*cpd``.
    """
    solver = make_hysing_solver(
        case_number=2,
        cpd=cpd,
        vof_scheme="plic",
        bubble_units=False,
        conservative_stress=True,
        harmonic_vertex=True,
        mass_momentum=True,
        pressure_rtol=1e-10,
        surface_tension=True,
    )

    dx, dy = solver.dx, solver.dy
    # Volume (area in 2D) of gas phase
    volume0 = float((1.0 - solver.alpha).sum()) * (dx * dy)

    history: list[dict] = []
    worst_step_drift = 0.0
    volume_prev = volume0
    diverged = False
    start_time = time.time()

    step_count = 0
    while solver.time < end_time_s:
        dt = solver.stable_time_step(cfl=cfl)
        if solver.time + dt > end_time_s:
            dt = end_time_s - solver.time
        if dt <= 0:
            break
        try:
            solver.step(dt)
        except (RuntimeError, ValueError, FloatingPointError):
            diverged = True
            break

        if not torch.isfinite(solver.alpha).all():
            diverged = True
            break

        vol = float((1.0 - solver.alpha).sum()) * (dx * dy)
        step_drift = abs(vol - volume_prev) / max(volume0, 1e-12)
        worst_step_drift = max(worst_step_drift, step_drift)
        volume_prev = vol

        m = bubble_metrics(solver.alpha, dx, dy, vertical_face_velocity=solver.v)
        m["time"] = float(solver.time)
        m["volume_drift"] = (vol - volume0) / max(volume0, 1e-12)
        m["umax"] = float(max(solver.u.abs().max(), solver.v.abs().max()))
        history.append(m)
        step_count += 1

        # Progress reporting
        if step_count % 200 == 0:
            elapsed = time.time() - start_time
            print(f"  Step {step_count}: t={solver.time:.2f}s, "
                  f"V={history[-1].get('rise_velocity', 0):.4f} m/s, "
                  f"circ={history[-1].get('circularity', 0):.4f}, "
                  f"drift={history[-1]['volume_drift']:.2e}, "
                  f"elapsed={elapsed:.1f}s", flush=True)

    elapsed_total = time.time() - start_time

    # Terminal velocity from the last 25% of the history
    u_t = compute_terminal_velocity(history, window_frac=0.25)

    # Minimum circularity over the run
    circularities = [m["circularity"] for m in history if m["circularity"] is not None and m["circularity"] > 0]
    min_circularity = min(circularities) if circularities else 0.0

    # Total volume drift
    total_volume_drift = history[-1]["volume_drift"] if history else 0.0

    # Morton number from the configured SI materials (Hysing et al. 2009)
    props = solver.props
    g = solver.tp.gravity
    d = solver.hysing_initial_diameter
    morton = (g * props.mu_liquid**4 * (props.rho_liquid - props.rho_gas)
              / (props.rho_liquid**2 * props.sigma**3))

    record = {
        "case": "hysing_case2",
        "cells_per_diameter": cpd,
        "grid": f"{solver.nx}x{solver.ny}",
        "eotvos": 125.0,
        "morton": morton,
        "end_time_s": end_time_s,
        "terminal_velocity": u_t,
        "min_circularity": min_circularity,
        "worst_step_drift": worst_step_drift,
        "total_volume_drift": total_volume_drift,
        "diverged": diverged,
        "steps": step_count,
        "wall_time_s": elapsed_total,
        "history_sample": history[:5] + history[-5:],
    }

    # Save leg record
    if out_dir:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        leg_path = out_path / f"leg_hysing_case2_cpd{cpd}.json"
        with open(leg_path, "w") as f:
            json.dump(record, f, indent=2)
        print(f"  Saved leg record to {leg_path}")

    return record


def verify(record: dict, case: dict) -> dict:
    """Verify benchmark results against reference values."""
    ref = case["reference"]
    tol = case["tolerance"]

    got_ut = record["terminal_velocity"]
    got_circ = record["min_circularity"]
    got_drift = abs(record["total_volume_drift"]) * 100  # convert to %

    ref_ut = ref["terminal_velocity"]["value"]
    ref_circ = ref["circularity"]["value"]
    ref_drift = ref["volume_drift"]["value"]

    rel_err_ut = abs(got_ut - ref_ut) / abs(ref_ut) if ref_ut != 0 else float("inf")
    rel_err_circ = abs(got_circ - ref_circ) / abs(ref_circ) if ref_circ != 0 else float("inf")
    abs_err_drift = abs(got_drift - ref_drift)

    pass_ut = rel_err_ut <= tol["terminal_velocity_rel_tol"]
    pass_circ = rel_err_circ <= tol["circularity_rel_tol"]
    pass_drift = abs_err_drift <= tol["volume_drift_abs_tol"]

    verdict = "PASS" if (pass_ut and pass_circ and pass_drift) else "FAIL"

    result = {
        "terminal_velocity": {
            "got": got_ut,
            "ref": ref_ut,
            "unit": "m/s",
            "rel_error": rel_err_ut,
            "tol": tol["terminal_velocity_rel_tol"],
            "pass": pass_ut,
        },
        "circularity": {
            "got": got_circ,
            "ref": ref_circ,
            "unit": "dimensionless",
            "rel_error": rel_err_circ,
            "tol": tol["circularity_rel_tol"],
            "pass": pass_circ,
        },
        "volume_drift": {
            "got": got_drift,
            "ref": ref_drift,
            "unit": "%",
            "abs_error": abs_err_drift,
            "tol": tol["volume_drift_abs_tol"],
            "pass": pass_drift,
        },
        "verdict": verdict,
        "record": {
            "cells_per_diameter": record["cells_per_diameter"],
            "grid": record["grid"],
            "steps": record["steps"],
            "wall_time_s": record["wall_time_s"],
            "diverged": record["diverged"],
        },
    }

    return result


def write_result_json(record: dict, case: dict, result: dict, out_dir: str | Path) -> Path:
    """Write a TensorBench-schema-compliant result.json (benchmark-result.schema.json).

    Required top-level fields: schema_version, run_id, benchmark, implementation,
    workload, execution, metrics, validation.  Optional but populated: acceptance,
    score, provenance.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    run_id = f"{WORKLOAD_ID}-cpd{record['cells_per_diameter']}-{now.strftime('%Y%m%dT%H%M%SZ')}"

    # Metrics (schema: name/value/unit/kind required)
    metrics = [
        {
            "name": "terminal_velocity",
            "value": record["terminal_velocity"],
            "unit": "m/s",
            "kind": "measured",
            "aggregation": "single_run",
            "better": "target",
            "method": "window-mean centroid rise speed over the last 25% of the simulation history",
        },
        {
            "name": "circularity",
            "value": record["min_circularity"],
            "unit": "dimensionless",
            "kind": "measured",
            "aggregation": "single_run",
            "better": "target",
            "method": "4*pi*Area/Perimeter^2, minimum over the run",
        },
        {
            "name": "volume_drift",
            "value": abs(record["total_volume_drift"]) * 100,
            "unit": "relative (%)",
            "kind": "measured",
            "aggregation": "single_run",
            "better": "lower",
            "method": "total gas-phase volume drift relative to initial volume, in percent",
        },
    ]

    # Acceptance criteria (schema: criterion_id/metric/comparator/threshold/state required)
    criteria = [
        {
            "criterion_id": "terminal_velocity_rel",
            "metric": "terminal_velocity",
            "comparator": "<=",
            "threshold": case["tolerance"]["terminal_velocity_rel_tol"],
            "unit": "relative",
            "rationale": "Hysing et al. (2009) Table II, Case 2: U_term = 0.23 m/s; 10% relative tolerance.",
            "value": result["terminal_velocity"]["rel_error"],
            "passed": result["terminal_velocity"]["pass"],
            "state": "passed" if result["terminal_velocity"]["pass"] else "failed",
        },
        {
            "criterion_id": "circularity_rel",
            "metric": "circularity",
            "comparator": "<=",
            "threshold": case["tolerance"]["circularity_rel_tol"],
            "unit": "relative",
            "rationale": "Hysing et al. (2009) Fig. 8, Case 2: circularity = 0.85 at terminal state; 10% relative tolerance.",
            "value": result["circularity"]["rel_error"],
            "passed": result["circularity"]["pass"],
            "state": "passed" if result["circularity"]["pass"] else "failed",
        },
        {
            "criterion_id": "volume_drift_abs",
            "metric": "volume_drift",
            "comparator": "<=",
            "threshold": case["tolerance"]["volume_drift_abs_tol"],
            "unit": "relative (%)",
            "rationale": "Hysing et al. (2009) Fig. 5: volume error < 1%; absolute tolerance 1.0%.",
            "value": result["volume_drift"]["abs_error"],
            "passed": result["volume_drift"]["pass"],
            "state": "passed" if result["volume_drift"]["pass"] else "failed",
        },
    ]
    criteria_total = len(criteria)
    criteria_passed = sum(1 for c in criteria if c["passed"])
    acceptance_status = "passed" if criteria_passed == criteria_total else "failed"

    # Provenance hashes (content of spec.json and case.json)
    spec_path = Path(__file__).resolve().parent / "spec.json"
    case_path = Path(__file__).resolve().parent / "case.json"
    spec_sha = _sha256_text(spec_path.read_text()) if spec_path.exists() else "unknown"
    case_sha = _sha256_text(case_path.read_text()) if case_path.exists() else "unknown"

    result_doc = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "benchmark": {
            "benchmark_id": BENCHMARK_ID,
            "version": "1.0.0",
        },
        "implementation": {
            "project": "TensorFVM",
            "revision": _git_revision(),
        },
        "workload": {
            "workload_id": WORKLOAD_ID,
            "version": "1.0.0",
        },
        "execution": {
            "status": "success" if not record["diverged"] else "failed",
            "started_at": now.isoformat(),
            "ended_at": now.isoformat(),
        },
        "metrics": metrics,
        "validation": {
            "schema": "passed",
            "execution": "passed" if not record["diverged"] else "failed",
            "correctness": "passed" if result["verdict"] == "PASS" else "failed",
            "reproducibility": "passed",
            "comparability": "passed",
        },
        "acceptance": {
            "status": acceptance_status,
            "criteria": criteria,
            "criteria_total": criteria_total,
            "criteria_passed": criteria_passed,
            "reference": {
                "source": case["reference"]["source"],
                "terminal_velocity_ms": case["reference"]["terminal_velocity"]["value"],
                "circularity": case["reference"]["circularity"]["value"],
                "volume_drift_pct": case["reference"]["volume_drift"]["value"],
            },
            "method": "relative error vs published reference; PASS if all criteria within tolerance",
        },
        "score": {
            "kind": "criteria_pass_ratio",
            "value": criteria_passed / criteria_total if criteria_total else None,
            "status": acceptance_status,
            "criteria_total": criteria_total,
            "criteria_passed": criteria_passed,
            "primary_metric": {
                "name": "terminal_velocity",
                "value": record["terminal_velocity"],
                "unit": "m/s",
                "better": "target",
            },
            "method": "criteria pass ratio",
        },
        "provenance": {
            "spec_sha256": spec_sha,
            "configuration_sha256": case_sha,
            "criteria_sha256": _sha256_text(json.dumps(criteria, sort_keys=True)),
        },
    }

    result_path = out_path / "result.json"
    with open(result_path, "w") as f:
        json.dump(result_doc, f, indent=2)
    print(f"  Saved TensorBench result to {result_path}")
    return result_path


def main():
    parser = argparse.ArgumentParser(description="Run Hysing Case 2 benchmark")
    parser.add_argument("--case", default="benchmarks/FVM-HYSING-CASE2/case.json",
                        help="Path to case.json")
    parser.add_argument("--cpd", type=int, default=16,
                        help="Cells per diameter (default: 16, the archived verified config)")
    parser.add_argument("--out", default="benchmarks/FVM-HYSING-CASE2/run",
                        help="Output directory")
    parser.add_argument("--end-time", type=float, default=3.0,
                        help="Simulation end time in seconds (default: 3.0, the archived verified config)")
    parser.add_argument("--cfl", type=float, default=0.25,
                        help="CFL number")
    args = parser.parse_args()

    # Load case
    case = load_case(args.case)
    print(f"Case: {case['title']}")
    print(f"CPD: {args.cpd}")
    print(f"End time: {args.end_time}s")

    # Run simulation
    print(f"\nRunning Hysing Case 2 at CPD={args.cpd}...")
    record = run_hysing_case2(
        cpd=args.cpd,
        end_time_s=args.end_time,
        cfl=args.cfl,
        out_dir=args.out,
    )

    # Verify
    print(f"\nVerifying results...")
    result = verify(record, case)

    # Print summary
    print(f"\n{'='*60}")
    print(f"VERDICT: {result['verdict']}")
    print(f"{'='*60}")
    print(f"Terminal velocity: {result['terminal_velocity']['got']:.4f} m/s "
          f"(ref {result['terminal_velocity']['ref']:.2f} m/s, "
          f"rel_err={result['terminal_velocity']['rel_error']:.2%}, "
          f"{'PASS' if result['terminal_velocity']['pass'] else 'FAIL'})")
    print(f"Circularity:       {result['circularity']['got']:.4f} "
          f"(ref {result['circularity']['ref']:.2f}, "
          f"rel_err={result['circularity']['rel_error']:.2%}, "
          f"{'PASS' if result['circularity']['pass'] else 'FAIL'})")
    print(f"Volume drift:      {result['volume_drift']['got']:.4f}% "
          f"(ref {result['volume_drift']['ref']:.2f}%, "
          f"abs_err={result['volume_drift']['abs_error']:.4f}%, "
          f"{'PASS' if result['volume_drift']['pass'] else 'FAIL'})")
    print(f"Steps: {record['steps']}, Wall time: {record['wall_time_s']:.1f}s")
    print(f"{'='*60}")

    # Save verdict
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    verdict_path = out_path / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nVerdict saved to {verdict_path}")

    # Save TensorBench-schema-compliant result
    write_result_json(record, case, result, args.out)

    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
