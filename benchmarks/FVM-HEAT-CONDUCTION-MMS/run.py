#!/usr/bin/env python3
"""FVM-HEAT-CONDUCTION-MMS: 2D steady heat conduction manufactured solution.

Solves ``-div(grad u) = +2*pi^2*sin(pi*x)*sin(pi*y)`` on ``[0,1]^2`` with
homogeneous Dirichlet walls, equivalently ``Laplacian(u) = -2*pi^2*sin(pi*x)*sin(pi*y)``
(the sign convention of the case's ``source_term``), on a 32/64/128 cell-centred
FVM ladder.  The discretisation is TensorFVM's own cell-centred conduction
operator (``tensorfvm.cht.energy._assemble_energy``, 5-point central differences
with half-cell Dirichlet wall conductance); the resulting SPD system is solved
with conjugate gradients (SciPy CG, the solver named in the case spec), and the
L2 error against ``u_exact = sin(pi*x)*sin(pi*y)`` is used to measure the
log-log convergence order.

Run from the repository root or from this directory:
    python benchmarks/FVM-HEAT-CONDUCTION-MMS/run.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import cg

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from tensorfvm.cht.energy import _assemble_energy, solve_steady_energy  # noqa: E402
from tensorfvm.verification.cellcentre_loglog import (  # noqa: E402
    adjacent_slopes,
    error_norms,
    loglog_slope,
    spacings,
    three_grid_readout,
)
from tensorfvm.verification.multi_grid import multi_grid_order  # noqa: E402
from make_figures import main as make_figures  # noqa: E402
from make_readme import write_readme  # noqa: E402


def load_case(path: Path = BASE / "case.json") -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative_uri(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _artifact(path: Path, name: str, media_type: str) -> dict:
    path = Path(path)
    return {
        "name": name,
        "uri": _relative_uri(path),
        "media_type": media_type,
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _validate_result_contract(result: dict) -> None:
    required_top = {
        "schema_version", "run_id", "benchmark", "implementation", "workload",
        "execution", "metrics", "validation",
    }
    missing = required_top - set(result)
    if missing:
        raise RuntimeError(f"TensorBench result missing top-level fields: {sorted(missing)}")
    if result["schema_version"] not in {"1.0.0", "1.1.0"}:
        raise RuntimeError("unsupported TensorBench result schema_version")
    for section, fields in {
        "benchmark": {"benchmark_id", "version"},
        "implementation": {"project", "revision"},
        "workload": {"workload_id", "version"},
        "execution": {"status", "started_at", "ended_at"},
        "validation": {"schema", "execution", "correctness", "reproducibility", "comparability"},
        "acceptance": {"status", "criteria", "criteria_total", "criteria_passed"},
        "score": {"kind", "value", "status"},
    }.items():
        absent = fields - set(result[section])
        if absent:
            raise RuntimeError(f"TensorBench result {section} missing: {sorted(absent)}")
    if result["execution"]["status"] not in {"success", "failed", "timeout", "interrupted", "invalid"}:
        raise RuntimeError("invalid TensorBench execution.status")
    for metric in result["metrics"]:
        if not {"name", "value", "unit", "kind"} <= set(metric):
            raise RuntimeError("TensorBench metric missing required fields")
        if metric["kind"] not in {"measured", "derived"}:
            raise RuntimeError("invalid TensorBench metric.kind")
        if not math.isfinite(float(metric["value"])):
            raise RuntimeError("TensorBench metric value must be finite")
    if result["acceptance"]["criteria_total"] != len(result["acceptance"]["criteria"]):
        raise RuntimeError("TensorBench acceptance criteria_total mismatch")
    if result["acceptance"]["criteria_passed"] > result["acceptance"]["criteria_total"]:
        raise RuntimeError("TensorBench acceptance criteria_passed exceeds total")


def _build_result(
    summary: dict,
    case: dict,
    spec: dict,
    out: Path,
    *,
    started_at: str,
    ended_at: str,
    duration_seconds: float,
    command: str,
    dirty: bool,
) -> dict:
    run_stamp = started_at.split("+", 1)[0].replace("-", "").replace(":", "")
    run_id = f"{case['code']}-{run_stamp}Z"
    passed = summary["verdict"] == "PASS"
    reference = spec["acceptance"]["reference"]
    criterion = spec["acceptance"]["criteria"][0]
    rel_error = float(summary["rel_error"]["convergence_order"])
    rows = summary["rows"]
    finest = max(rows, key=lambda row: row["nx"])

    metrics = [
        {
            "name": "convergence_order",
            "value": float(summary["got"]["convergence_order"]),
            "unit": "dimensionless",
            "kind": "derived",
            "aggregation": "loglog_least_squares",
            "better": "target",
            "method": "Least-squares slope of log(L2 centroid error) versus log(h=1/n).",
            "samples": [float(value) for value in summary["pair_slopes"]["centroid"]],
        },
        {
            "name": "convergence_order_cell_average",
            "value": float(summary["got"]["convergence_order_cell_average"]),
            "unit": "dimensionless",
            "kind": "derived",
            "aggregation": "loglog_least_squares",
            "better": "target",
            "method": "Least-squares slope using exact cell averages of the analytic solution.",
            "samples": [float(value) for value in summary["pair_slopes"]["cell_average"]],
        },
    ]
    metrics.append({
        "name": "convergence_order_relative_error",
        "value": rel_error,
        "unit": "dimensionless",
        "kind": "derived",
        "aggregation": "single_run",
        "better": "lower",
        "method": "abs(got-ref)/abs(ref).",
        "samples": [rel_error],
    })
    for row in rows:
        metrics.append({
            "name": f"l2_error_n{row['nx']}",
            "value": float(row["l2_error_centroid"]),
            "unit": "dimensionless",
            "kind": "measured",
            "aggregation": "single_run",
            "better": "lower",
            "method": "sqrt(mean((u_h-u_exact)^2)) at cell centroids.",
            "samples": [float(row["l2_error_centroid"])],
        })

    artifact_specs = [
        (BASE / "spec.json", "spec.json", "application/json"),
        (BASE / "case.json", "case.json", "application/json"),
        (out / "results.json", "results.json", "application/json"),
        (out / "verdict.json", "verdict.json", "application/json"),
        (out / f"fields_n{finest['nx']}.npz", f"fields_n{finest['nx']}.npz", "application/octet-stream"),
        (out / "figures" / f"field_n{finest['nx']}.png", f"field_n{finest['nx']}.png", "image/png"),
        (out / "figures" / "convergence.png", "convergence.png", "image/png"),
        (BASE / "audit.json", "audit.json", "application/json"),
    ]
    artifacts = [_artifact(path, name, media_type) for path, name, media_type in artifact_specs if path.exists()]

    audit_state = "inconclusive"
    audit_note = "independent audit artifact not present"
    audit_path = BASE / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_order = float(audit.get("rerun_got", {}).get("convergence_order", "nan"))
        if audit.get("verdict") == "PASS" and math.isclose(
            audit_order, float(summary["got"]["convergence_order"]), rel_tol=1e-9, abs_tol=1e-12
        ):
            audit_state = "passed"
            audit_note = "independent R1 audit reproduced the convergence order"
        else:
            audit_note = "independent audit present but did not reproduce this run"

    result = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "benchmark": {
            "benchmark_id": spec["benchmark"]["benchmark_id"],
            "version": spec["benchmark"]["version"],
        },
        "implementation": {
            "project": "TensorFVM",
            "revision": _git("rev-parse", "HEAD"),
            "dirty": dirty,
            "version": _package_version("tensorfvm"),
        },
        "workload": {
            "workload_id": spec["workload"]["workload_id"],
            "version": spec["workload"]["version"],
            "configuration": {
                **case["params"],
                "grid_ladder": list(summary["grid_ladder"]),
                "solver_tol": float(summary["solver"]["rtol"]),
                "grid_results": rows,
            },
            "repetitions": int(spec["protocol"]["repetitions"]),
        },
        "environment": {
            "os": platform.system(),
            "architecture": platform.machine(),
            "cpu": platform.processor() or "unknown",
            "cpu_cores": int(os.cpu_count() or 1),
            "runtime": {"python": platform.python_version()},
            "dependencies": {
                "numpy": _package_version("numpy"),
                "scipy": _package_version("scipy"),
                "matplotlib": _package_version("matplotlib"),
            },
            "precision": "float64",
            "parallelism": {"solver": "serial", "grid_levels": len(rows)},
        },
        "execution": {
            "status": "success",
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": float(duration_seconds),
            "exit_code": 0 if passed else 2,
            "command": command,
            "timeout_seconds": float(spec["execution"]["timeout_seconds"]),
            "notes": "Execution completed; scientific acceptance is reported separately in acceptance.status.",
        },
        "metrics": metrics,
        "artifacts": artifacts,
        "validation": {
            "schema": "not_checked",
            "execution": "passed",
            "correctness": "passed" if passed else "failed",
            "reproducibility": audit_state,
            "comparability": "passed",
            "details": (
                "Required TensorBench result fields are checked before writing. "
                "CG convergence, true-residual and operator-symmetry gates passed; "
                f"{audit_note}."
            ),
        },
        "acceptance": {
            "status": "passed" if passed else "failed",
            "criteria": [{
                "criterion_id": criterion["criterion_id"],
                "metric": criterion["metric"],
                "comparator": criterion["comparator"],
                "threshold": float(criterion["threshold"]),
                "unit": criterion["unit"],
                "rationale": criterion["rationale"],
                "value": rel_error,
                "passed": bool(passed),
                "state": "passed" if passed else "failed",
            }],
            "criteria_total": 1,
            "criteria_passed": 1 if passed else 0,
            "reference": reference,
            "method": "abs(got-ref)/abs(ref) <= rel_tol",
        },
        "score": {
            "kind": "criteria_pass_ratio",
            "value": 1.0 if passed else 0.0,
            "status": "passed" if passed else "failed",
            "criteria_total": 1,
            "criteria_passed": 1 if passed else 0,
            "primary_metric": {
                "name": "convergence_order",
                "value": float(summary["got"]["convergence_order"]),
                "unit": "dimensionless",
                "better": "target",
            },
            "method": "Deterministic criteria pass ratio plus the declared primary metric.",
        },
        "provenance": {
            "spec_sha256": _sha256_file(BASE / "spec.json"),
            "configuration_sha256": _sha256_file(BASE / "case.json"),
            "criteria_sha256": _canonical_sha256(spec["acceptance"]["criteria"]),
            "repetitions": [{
                "run_id": run_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "command": command,
            }],
        },
    }
    _validate_result_contract(result)
    result["validation"]["schema"] = "passed"
    return result


def solve_grid(n: int, *, solver_tol: float = 1e-13, max_iter: int = 10000,
               superlu_crosscheck: bool = True) -> dict:
    """Solve one uniform n x n grid and measure the error against the analytic u."""
    h = 1.0 / n
    dx = np.full(n, h)
    dy = np.full(n, h)
    xc = (np.arange(n) + 0.5) * h
    yc = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xc, yc)  # shape (ny, nx)

    exact_centroid = np.sin(math.pi * X) * np.sin(math.pi * Y)
    # Exact cell average of sin(pi*x)*sin(pi*y) over each uniform cell.
    a = np.arange(n) * h
    b = a + h
    cx = (np.cos(math.pi * a) - np.cos(math.pi * b)) / (math.pi * h)
    exact_average = np.outer(cx, cx)

    # -div(grad T) = q with q = +2*pi^2*sin*sin  <=>  Laplacian(T) = source_term.
    source = 2.0 * math.pi ** 2 * exact_centroid
    kappa = np.ones((n, n))
    flux_e = np.zeros((n, n + 1))
    flux_n = np.zeros((n + 1, n))
    bc = {side: {"type": "dirichlet", "values": 0.0}
          for side in ("west", "east", "south", "north")}

    started = time.perf_counter()
    A, rhs_signed, _ = _assemble_energy(
        dx, dy, kappa, flux_e, flux_n, bc, source, 0.0, 0.0
    )
    # _assemble_energy returns A T = b with A negative definite and b = -rhs;
    # flip both signs so the system handed to CG is symmetric positive definite.
    M = (-A).tocsr()
    rhs = -rhs_signed
    symmetry_error = float(abs(M - M.T).max())
    if symmetry_error > 1e-12 * float(abs(M).max()):
        raise RuntimeError(f"assembled operator is not symmetric: {symmetry_error}")

    iteration_count = [0]

    def callback(_x):
        iteration_count[0] += 1

    solution, info = cg(
        M, rhs, rtol=solver_tol, atol=0.0, maxiter=max_iter, callback=callback
    )
    elapsed = time.perf_counter() - started
    if info != 0:
        raise RuntimeError(f"CG did not converge on n={n}: info={info}")
    true_residual = float(
        np.linalg.norm(M @ solution - rhs) / np.linalg.norm(rhs)
    )
    if not np.isfinite(true_residual) or true_residual > 10.0 * solver_tol:
        raise RuntimeError(
            f"CG true residual {true_residual:.3e} exceeds gate on n={n}"
        )

    computed = solution.reshape(n, n)
    norms_centroid = error_norms(computed, exact_centroid)
    norms_average = error_norms(computed, exact_average)

    # Exact discrete prediction: the sine mode is an eigenvector of the 5-point
    # operator, so T/ u = (2*pi^2*h^2)/(4*(1-cos(pi*h))).
    discrete_ratio = (2.0 * math.pi ** 2 * h ** 2) / (4.0 * (1.0 - math.cos(math.pi * h)))
    exact_l2_norm = math.sqrt(float(np.mean(exact_centroid ** 2)))
    predicted_l2_error = abs(discrete_ratio - 1.0) * exact_l2_norm

    crosscheck = None
    if superlu_crosscheck:
        direct, _info = solve_steady_energy(
            dx, dy, kappa, flux_e, flux_n, bc, source=source, high_order=False
        )
        crosscheck = {
            "backend": "tensorfvm.cht.energy.solve_steady_energy (scipy SuperLU)",
            "max_abs_difference_vs_cg": float(np.max(np.abs(direct - computed))),
        }

    row = {
        "nx": n,
        "ny": n,
        "cells": n * n,
        "h": h,
        "l2_error_centroid": norms_centroid["l2"],
        "l1_error_centroid": norms_centroid["l1"],
        "linf_error_centroid": norms_centroid["linf"],
        "l2_error_cell_average": norms_average["l2"],
        "l1_error_cell_average": norms_average["l1"],
        "linf_error_cell_average": norms_average["linf"],
        "exact_l2_norm": exact_l2_norm,
        "predicted_l2_error_centroid": predicted_l2_error,
        "prediction_rel_deviation": abs(norms_centroid["l2"] - predicted_l2_error)
        / predicted_l2_error,
        "discrete_ratio_to_exact_mode": discrete_ratio,
        "cg_iterations": iteration_count[0],
        "cg_true_relative_residual": true_residual,
        "operator_symmetry_error": symmetry_error,
        "operator_diagonal_min": float(M.diagonal().min()),
        "elapsed_s": elapsed,
        "superlu_crosscheck": crosscheck,
    }
    return {
        "row": row,
        "computed": computed,
        "exact_centroid": exact_centroid,
        "exact_average": exact_average,
        "error": computed - exact_centroid,
    }


def run(ladder: list[int], *, solver_tol: float = 1e-13) -> dict:
    case = load_case()
    reference_order = float(case["ref"][0]["value"])
    rel_tol = float(case["tolerance"]["rel_tol"])

    results = [solve_grid(n, solver_tol=solver_tol) for n in ladder]
    rows = [item["row"] for item in results]
    h = spacings(ladder)  # 1/n coarse -> fine
    l2_centroid = [row["l2_error_centroid"] for row in rows]
    l2_average = [row["l2_error_cell_average"] for row in rows]

    got_order = loglog_slope(h, l2_centroid)
    got_order_average = loglog_slope(h, l2_average)
    pair_centroid = adjacent_slopes(h, l2_centroid)
    pair_average = adjacent_slopes(h, l2_average)

    corroboration = {}
    if len(ladder) == 3:
        readout = three_grid_readout(
            ladder, l2_centroid, theory_order=reference_order
        )
        study = multi_grid_order(
            list(reversed(h)), list(reversed(l2_centroid)),
            theory_order=reference_order,
        )
        corroboration = {
            "three_grid_readout": readout,
            "multi_grid_order": asdict(study),
        }

    rel_error = abs(got_order - reference_order) / abs(reference_order)
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    artifacts = [
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/spec.json",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/case.json",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/result.json",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/results.json",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/verdict.json",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/README.md",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/fields_n128.npz",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/figures/field_n128.png",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/figures/convergence.png",
        "benchmarks/FVM-HEAT-CONDUCTION-MMS/audit.json",
    ]
    notes = (
        "Reference checked and retained at 2.0 (unchanged): for the 5-point central "
        "difference of -div(grad u)=q on the sine mode, lambda_h=4(1-cos(pi*h)) vs "
        "continuous 2*pi^2 gives relative truncation (pi^2/12)h^2+O(h^4), hence L2 "
        "order 2.0. Primary metric is the log-log least-squares slope of the "
        "centroid-sampled discrete L2 error vs h over 32/64/128, as specified. "
        f"Measured order {got_order:.6f} (rel_error {rel_error:.3e} <= {rel_tol}); "
        f"cell-average L2 order {got_order_average:.6f}; adjacent slopes "
        f"{', '.join(f'{v:.6f}' for v in pair_centroid)}. "
        "Sign convention: case source_term=-2*pi^2*sin*sin is Laplacian(u); "
        "tensorfvm.cht.energy assembles -div(grad T)=q with q=+2*pi^2*sin*sin. "
        "TensorFVM's public steady conduction path hard-wires SuperLU, so run.py "
        "reuses the shared FVM assembly (cht.energy._assemble_energy) with SciPy CG "
        "and cross-checks the solution against solve_steady_energy (SuperLU) on "
        "every grid. The sine mode is an exact discrete eigenvector, so CG converges "
        "in a few iterations; the linear solve is not the bottleneck. "
        "Knowledge checks: related TensorFVM convergence-verification capability "
        "cards and oss_solutions #414 were found, but no duplicate formal "
        "heat-conduction MMS case. negative_knowledge_ledger #4495 flags missing "
        "checks.reason and #4426 flags reference/locator transcription; neither "
        "blocks this case after the independent R1 audit."
    )

    summary = {
        "schema": "tensorfvm.benchmark.verdict/1",
        "mission_id": int(case["mission_id"]),
        "round": int(case["round"]),
        "code": case["code"],
        "title": case["title"],
        "verdict": verdict,
        "ref": {"convergence_order": reference_order},
        "got": {
            "convergence_order": got_order,
            "convergence_order_cell_average": got_order_average,
        },
        "rel_error": {
            "convergence_order": rel_error,
            "convergence_order_cell_average": abs(got_order_average - reference_order)
            / abs(reference_order),
        },
        "tolerance": {"rel_tol": rel_tol},
        "grid_ladder": list(ladder),
        "solver": {
            "name": "conjugate gradients (scipy.sparse.linalg.cg)",
            "rtol": solver_tol,
            "operator": "tensorfvm.cht.energy._assemble_energy",
        },
        "rows": rows,
        "pair_slopes": {
            "centroid": pair_centroid,
            "cell_average": pair_average,
        },
        "corroboration": corroboration,
        "repro_cmd": "python benchmarks/FVM-HEAT-CONDUCTION-MMS/run.py",
        "artifacts": artifacts,
        "notes": notes,
    }
    return {"case": case, "summary": summary, "results": results}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx-ladder", default=None,
                        help="comma-separated cell counts per direction, e.g. 32,64,128")
    parser.add_argument("--out", type=Path, default=BASE,
                        help="output directory for result.json/results.json/verdict.json/fields")
    parser.add_argument("--solver-tol", type=float, default=1e-13,
                        help="CG relative tolerance")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)

    case = load_case()
    if args.nx_ladder:
        ladder = [int(part) for part in args.nx_ladder.split(",") if part.strip()]
    else:
        ladder = [int(n) for n in case["grid_ladder"]]
    if len(ladder) < 2:
        parser.error("at least two grid levels are required")
    if ladder != sorted(ladder) or len(set(ladder)) != len(ladder):
        parser.error("grid ladder must be strictly increasing")
    if any(n <= 0 for n in ladder):
        parser.error("grid levels must be positive")
    if args.solver_tol <= 0:
        parser.error("solver tolerance must be positive")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((BASE / "spec.json").read_text(encoding="utf-8"))
    started_at = _utc_now()
    started = time.perf_counter()
    dirty = bool(_git("status", "--porcelain"))

    payload = run(ladder, solver_tol=args.solver_tol)
    summary = payload["summary"]
    results = payload["results"]

    (out / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    verdict = {
        "mission_id": summary["mission_id"],
        "round": summary["round"],
        "verdict": summary["verdict"],
        "ref": summary["ref"],
        "got": {"convergence_order": summary["got"]["convergence_order"]},
        "rel_error": {"convergence_order": summary["rel_error"]["convergence_order"]},
        "tolerance": summary["tolerance"],
        "repro_cmd": summary["repro_cmd"],
        "artifacts": summary["artifacts"],
        "notes": summary["notes"],
    }
    (out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    finest = max(results, key=lambda item: item["row"]["nx"])
    row = finest["row"]
    np.savez_compressed(
        out / f"fields_n{row['nx']}.npz",
        x=((np.arange(row["nx"]) + 0.5) * row["h"]),
        y=((np.arange(row["nx"]) + 0.5) * row["h"]),
        u_computed=finest["computed"],
        u_exact=finest["exact_centroid"],
        u_exact_cell_average=finest["exact_average"],
        error=finest["error"],
    )
    make_figures(out)

    ended_at = _utc_now()
    duration_seconds = time.perf_counter() - started
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), *raw_argv])
    result = _build_result(
        summary,
        case,
        spec,
        out,
        started_at=started_at,
        ended_at=ended_at,
        duration_seconds=duration_seconds,
        command=command,
        dirty=dirty,
    )
    (out / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    readme = write_readme(BASE, out)
    result["artifacts"].append(_artifact(readme, "README.md", "text/markdown"))
    _validate_result_contract(result)
    (out / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(json.dumps({
        "verdict": summary["verdict"],
        "convergence_order": summary["got"]["convergence_order"],
        "convergence_order_cell_average": summary["got"]["convergence_order_cell_average"],
        "rel_error": summary["rel_error"]["convergence_order"],
        "rel_tol": summary["tolerance"]["rel_tol"],
        "result": str(out / "result.json"),
        "rows": [
            {"n": r["nx"], "h": r["h"], "l2": r["l2_error_centroid"],
             "l2_avg": r["l2_error_cell_average"], "cg_iter": r["cg_iterations"],
             "cg_res": r["cg_true_relative_residual"]}
            for r in summary["rows"]
        ],
    }, indent=2))
    return 0 if summary["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
