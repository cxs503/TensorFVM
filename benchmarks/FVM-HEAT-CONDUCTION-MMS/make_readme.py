#!/usr/bin/env python3
"""Generate the benchmark README and repository index from JSON evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]


def _load(base: Path, out: Path | None = None) -> tuple[dict, dict, dict, dict]:
    data_dir = BASE if out is None else Path(out)
    spec = json.loads((base / "spec.json").read_text(encoding="utf-8"))
    case = json.loads((base / "case.json").read_text(encoding="utf-8"))
    result = json.loads((data_dir / "result.json").read_text(encoding="utf-8"))
    verdict = json.loads((data_dir / "verdict.json").read_text(encoding="utf-8"))
    return spec, case, result, verdict


def render_readme(spec: dict, case: dict, result: dict, verdict: dict) -> str:
    params = case["params"]
    reference = spec["acceptance"]["reference"]
    criterion = spec["acceptance"]["criteria"][0]
    ref = float(verdict["ref"]["convergence_order"])
    got = float(verdict["got"]["convergence_order"])
    rel = float(verdict["rel_error"]["convergence_order"])
    tol = float(verdict["tolerance"]["rel_tol"])
    status = verdict["verdict"]
    runtime = float(result["execution"]["duration_seconds"])
    solver_tol = float(result["workload"]["configuration"]["solver_tol"])
    grid_results = result["workload"]["configuration"]["grid_results"]
    finest = max(grid_results, key=lambda row: row["nx"])
    metrics = {item["name"]: item["value"] for item in result["metrics"]}
    got_avg = float(metrics["convergence_order_cell_average"])
    rel_avg = abs(got_avg - ref) / abs(ref)
    command = " ".join(spec["workload"]["command"])

    row_lines = []
    for row in grid_results:
        row_lines.append(
            f"| {row['nx']} | {row['h']:.6e} | {row['l2_error_centroid']:.6e} | "
            f"{row['l2_error_cell_average']:.6e} | {row['cg_iterations']} | "
            f"{row['cg_true_relative_residual']:.2e} | "
            f"{row['superlu_crosscheck']['max_abs_difference_vs_cg']:.2e} |"
        )
    row_table = "\n".join(row_lines)

    return f"""# {case['code']}

**Status: {status}.** {spec['benchmark']['description']}

## Problem

The case solves the steady Poisson equation on `{params['domain']}` with the
manufactured solution `{params['u_exact']}` and `{params['boundary']}`. The
source term is `{params['source_term']}`. TensorFVM assembles
`-div(grad(T)) = q`, so the run passes `q = +2*pi^2*sin(pi*x)*sin(pi*y)`; this is
the same PDE as `Laplacian(u) = source_term`.

The primary metric is the log-log least-squares slope of the centroid-sampled
L2 error versus `h = 1/n`. The exact cell-average L2 error is reported as a
companion metric.

## Parameters

| Parameter | Value |
|---|---|
| Domain | {params['domain']} |
| Analytic solution | {params['u_exact']} |
| Source term | {params['source_term']} |
| Boundary condition | {params['boundary']} |
| Grid ladder | {params['grid_ladder']} |
| Discretisation | {params['discretisation']} |
| Linear solver | {params['linear_solver']} |
| L2 error definition | {params['l2_error_definition']} |
| CG relative tolerance | {solver_tol:.0e} |

## Reference and tolerance

| Quantity | Reference | Unit | Source | Locator |
|---|---:|---|---|---|
| {reference['quantity']} | {ref} | {reference['unit']} | {reference['source']} | {reference['locator']} |

The predeclared acceptance criterion is `{criterion['metric']} {criterion['comparator']} {tol}`
(`rel_tol = {tol}`). Rationale: {criterion['rationale']}

## Results

All numbers below are injected from `result.json` and `verdict.json`.

| n | h | centroid L2 | cell-average L2 | CG iterations | CG true residual | max abs difference vs SuperLU |
|---:|---:|---:|---:|---:|---:|---:|
{row_table}

| Metric | Ref | Got | Relative error | Tolerance | Result |
|---|---:|---:|---:|---:|---|
| convergence_order | {ref} | {got:.9f} | {rel:.6e} | {tol} | {status} |
| convergence_order_cell_average | {ref} | {got_avg:.9f} | {rel_avg:.6e} | {tol} | {status} |

## Reproduce

```bash
{command}
```

Measured wall-clock duration for the committed run: {runtime:.3f} s.

## Artifacts

- Formal specification: `benchmarks/{case['code']}/spec.json`
- TensorBench result: `benchmarks/{case['code']}/result.json`
- Detailed numerical results: `benchmarks/{case['code']}/results.json`
- Verdict: `benchmarks/{case['code']}/verdict.json`
- Independent audit: `benchmarks/{case['code']}/audit.json`
- Finest field: `benchmarks/{case['code']}/fields_n{finest['nx']}.npz`
- Field cloud maps: `benchmarks/{case['code']}/figures/field_n{finest['nx']}.png`
- Convergence and centerline curves: `benchmarks/{case['code']}/figures/convergence.png`

## Limitations

- The sine mode is an exact eigenvector of the five-point operator, so this case
  verifies spatial order but is not a stress test for CG on a general spectrum.
- The primary error uses cell-centre samples; the exact cell-average companion
  changes the error constant but not the observed order.
- Three grid levels provide no residual degree of freedom for an order standard
  error; adjacent slopes and the independent SuperLU cross-check are reported
  instead.
- The public `solve_steady_energy` path hard-wires SuperLU. The benchmark reuses
  the same TensorFVM assembly with SciPy CG and cross-checks every grid against
  SuperLU.
- Scope is uniform Cartesian grids, constant conductivity, steady diffusion and
  homogeneous Dirichlet walls. Non-uniform/non-orthogonal grids, variable
  coefficients, Robin/Neumann walls and transient diffusion are not covered.
"""


def render_index(spec: dict, case: dict, result: dict, verdict: dict) -> str:
    reference = spec["acceptance"]["reference"]
    tol = float(verdict["tolerance"]["rel_tol"])
    status = verdict["verdict"]
    return f"""# TensorFVM benchmark index

| Code | Physics | Reference source | Tolerance | Status |
|---|---|---|---|---:|
| {case['code']} | {spec['benchmark']['description']} | {reference['source']} | rel_tol={tol} | {status} |
"""


def write_readme(base: Path = BASE, out: Path | None = None) -> Path:
    spec, case, result, verdict = _load(Path(base), out)
    target_dir = BASE if out is None else Path(out)
    target = target_dir / "README.md"
    target.write_text(render_readme(spec, case, result, verdict), encoding="utf-8")
    return target


def write_index(base: Path = BASE) -> Path:
    spec, case, result, verdict = _load(Path(base), Path(base))
    target = REPO_ROOT / "benchmarks" / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_index(spec, case, result, verdict), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--index", action="store_true", help="also regenerate benchmarks/README.md")
    args = parser.parse_args()
    print("wrote", write_readme(args.base, args.out))
    if args.index:
        print("wrote", write_index(args.base))


if __name__ == "__main__":
    main()
