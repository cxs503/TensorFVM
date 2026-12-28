# FVM-HEAT-CONDUCTION-MMS

**Status: PASS.** 2D steady heat conduction (Poisson) with u(x,y)=sin(pi*x)*sin(pi*y) on [0,1]^2 and homogeneous Dirichlet walls; grades the L2 error convergence order on a 32/64/128 grid ladder.

## Problem

The case solves the steady Poisson equation on `[0,1]^2` with the
manufactured solution `sin(pi*x)*sin(pi*y)` and `Dirichlet (u=0 on all walls)`. The
source term is `-2*pi^2*sin(pi*x)*sin(pi*y)`. TensorFVM assembles
`-div(grad(T)) = q`, so the run passes `q = +2*pi^2*sin(pi*x)*sin(pi*y)`; this is
the same PDE as `Laplacian(u) = source_term`.

The primary metric is the log-log least-squares slope of the centroid-sampled
L2 error versus `h = 1/n`. The exact cell-average L2 error is reported as a
companion metric.

## Parameters

| Parameter | Value |
|---|---|
| Domain | [0,1]^2 |
| Analytic solution | sin(pi*x)*sin(pi*y) |
| Source term | -2*pi^2*sin(pi*x)*sin(pi*y) |
| Boundary condition | Dirichlet (u=0 on all walls) |
| Grid ladder | 32x32, 64x64, 128x128 |
| Discretisation | TensorFVM cell-centred FVM conduction operator (tensorfvm.cht.energy._assemble_energy): 5-point central difference with face-half-cell Dirichlet conductance |
| Linear solver | SciPy conjugate gradients (scipy.sparse.linalg.cg) on the symmetric positive definite assembled operator, rtol=1e-13 |
| L2 error definition | discrete L2 norm sqrt(mean((u_h - u_exact)^2)) at cell centroids over all cells; the exact cell-average L2 norm is also reported |
| CG relative tolerance | 1e-13 |

## Reference and tolerance

| Quantity | Reference | Unit | Source | Locator |
|---|---:|---|---|---|
| convergence_order (log-log slope of L2 error vs grid spacing) | 2.0 | dimensionless | 2nd-order central differences for the Poisson equation | Expected convergence order = 2.0 for a 2nd-order scheme; measured via log-log least-squares fit over the 32/64/128 grid ladder |

The predeclared acceptance criterion is `convergence_order_relative_error <= 0.1`
(`rel_tol = 0.1`). Rationale: Reference convergence order 2.0 follows from 2nd-order central differences for the Poisson equation; the mission predeclared rel_tol=0.1 for the log-log slope. Source: 2nd-order central differences for the Poisson equation; Ferziger & Peric, Computational Methods for Fluid Dynamics; LeVeque, Finite Difference Methods for Ordinary and Partial Differential Equations.

## Results

All numbers below are injected from `result.json` and `verdict.json`.

| n | h | centroid L2 | cell-average L2 | CG iterations | CG true residual | max abs difference vs SuperLU |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.125000e-02 | 4.017888e-04 | 8.032551e-04 | 1 | 2.61e-14 | 4.55e-15 |
| 64 | 1.562500e-02 | 1.004109e-04 | 2.008016e-04 | 2 | 8.06e-14 | 8.77e-15 |
| 128 | 7.812500e-03 | 2.510046e-05 | 5.019966e-05 | 3 | 2.91e-13 | 4.55e-14 |

| Metric | Ref | Got | Relative error | Tolerance | Result |
|---|---:|---:|---:|---:|---|
| convergence_order | 2.0 | 2.000325950 | 1.629750e-04 | 0.1 | PASS |
| convergence_order_cell_average | 2.0 | 2.000054401 | 2.720031e-05 | 0.1 | PASS |

## Reproduce

```bash
python benchmarks/FVM-HEAT-CONDUCTION-MMS/run.py --nx-ladder 32,64,128 --out runs/heat-conduction-mms
```

Measured wall-clock duration for the committed run: 1.815 s.

## Artifacts

- Formal specification: `benchmarks/FVM-HEAT-CONDUCTION-MMS/spec.json`
- TensorBench result: `benchmarks/FVM-HEAT-CONDUCTION-MMS/result.json`
- Detailed numerical results: `benchmarks/FVM-HEAT-CONDUCTION-MMS/results.json`
- Verdict: `benchmarks/FVM-HEAT-CONDUCTION-MMS/verdict.json`
- Independent audit: `benchmarks/FVM-HEAT-CONDUCTION-MMS/audit.json`
- Finest field: `benchmarks/FVM-HEAT-CONDUCTION-MMS/fields_n128.npz`
- Field cloud maps: `benchmarks/FVM-HEAT-CONDUCTION-MMS/figures/field_n128.png`
- Convergence and centerline curves: `benchmarks/FVM-HEAT-CONDUCTION-MMS/figures/convergence.png`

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
