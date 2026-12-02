# Closed-form half-plane direction and safeguarded block-moment projection

For occupied fraction f take the smaller phase area a = min(f,1−f), reduce the moment direction to its first octant, and write r for the ratio of the smaller to the larger absolute moment. In the trapezoid branch the facet slope s solves r s² + 2s − 12r a(1−a) = 0. If its positive root exceeds 2a, the occupied corner is triangular. In that branch z = √s solves r A z² + (1−r) z/2 − A = 0, with A = √(2a)/3. Evaluate both positive roots with rationalized denominators and restore the component signs and octant. This replaces 48 bisections in the installed moment-direction operator.

For Euclidean projection onto the fixed-area moment set, first check whether the target is inside the radial boundary. Pure cells project to zero. For an exterior target with absolute components X ≥ Y, solve (Y−mᵧ) − s(X−mₓ) = 0. The slope lies between the radial support slope and Y/X. At every support point mₓ′ = −s mᵧ′; use this derivative for Newton iteration inside that bracket. For a block, the same support identity applies to sums, giving a safeguarded Newton update for the fixed-sum construction. Regression controls cover all octants, the triangular/trapezoidal transition, boundary points displaced along their outward normal, and the aggregate of multiple independent extremal cuts.

## Microbenchmarks

These measurements used float64 on one CPU thread. The normal benchmark (seed 93) uses random fractions with half the rows set to pure, moments from random half-planes, three warmups and the median of 11 process-CPU timings. The projection benchmark (seed 458) includes pure cells and both interior and exterior targets, and reports the median of 11 batches of ten calls. Inputs and outputs are identical in shape on both revisions. [Numeric results and coupled controls](artifacts/leg_hysing/analytic_moment_repair_cost.json)

| Grid rows × columns | Bisection (ms) | Quadratic (ms) | Speedup | Max normal component change |
|---|---:|---:|---:|---:|
| 128 × 64 | 9.401 | 0.640 | 14.69 | 2.8e-15 |
| 256 × 128 | 34.048 | 3.977 | 8.56 | 7.9e-15 |
| 512 × 256 | 161.262 | 9.165 | 17.60 | 9e-15 |

| Cells in projection | Bisection (ms) | Newton (ms) | Speedup | Max projected component change |
|---:|---:|---:|---:|---:|
| 4 | 0.700 | 0.158 | 4.44 | 1.4e-16 |
| 16 | 0.713 | 0.187 | 3.82 | 1.7e-16 |
| 256 | 0.942 | 0.301 | 3.13 | 3e-16 |
| 4096 | 3.965 | 1.015 | 3.91 | 3.9e-16 |

## Coupled timing

Run the complete 16-cell-per-diameter Case 2 feedback comparison from 2.8 to 3 s. Both executions include initialization from rest, all 9 matched branch steps, and the native contour comparisons. Process CPU time inside the run fell from 36.03 s to 14.71 s (2.45 ×). The largest change in terminal area L1 over the three reference groups was 0.01226 cm². Small differences in feasible moment allocations propagate through the nonlinear coupled update.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.8 --aligned-moment-curvature --match-work
```
