# Enforcing feasible phase moments while preserving their block sum

For a fixed occupied area in a square cell, the possible two-component first moments form a convex set. A half-plane maximizes the moment in any chosen direction. The possible sum of moments in a block is also convex, with its support point obtained by summing the individual support points in the same direction. Inverting the direction on one octant establishes whether a requested sum is attainable and gives one feasible allocation. Cell areas stay fixed during this repair, so preserving the sum also preserves the block's physical phase centroid.

Start with the bounded-area, trapezoidal-source update on the frozen Case 2 MAC field. In a 2 × 2 block containing an infeasible cell, first attempt to repair only the infeasible cells. If needed, include the other cells. Unresolved blocks are reconsidered in successively larger dyadic blocks. The constructive allocation blends the radial projections of the original moments with a feasible block allocation when the block has sufficient slack. A second variant minimizes the sum of squared changes in the selected cells. It projects onto each cell's feasible set and solves for a shared two-component Lagrange multiplier. The implementation checks feasibility and closure and retains the constructive result if the numerical minimization cannot improve it. An impossible block is reported explicitly. [Initial balance and traced polygon reference](HYSING-FROZEN-MAC-MOMENT-STEP.md) · [All errors and repair budgets](artifacts/leg_hysing/conservative_moment_repair.json)

| Cells per diameter | Group | Infeasible cells before repair | Largest repair block (cells per side) | Cells changed by closest repair | Before repair moment increment L1 (m³) | Constructive (m³) | Closest (m³) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 64 | 16 | 146 | 1.927e-05 | 4.749e-05 | 2.135e-05 |
| 16 | FreeLIFE | 49 | 16 | 163 | 2.967e-05 | 4.312e-05 | 2.915e-05 |
| 16 | MooNMD | 56 | 16 | 179 | 2.477e-05 | 4.719e-05 | 2.43e-05 |
| 32 | TP2D | 127 | 32 | 323 | 2.688e-06 | 5.949e-06 | 2.674e-06 |
| 32 | FreeLIFE | 122 | 32 | 403 | 4.021e-06 | 6.989e-06 | 4.15e-06 |
| 32 | MooNMD | 140 | 32 | 345 | 2.949e-06 | 5.383e-06 | 3.145e-06 |
| 64 | TP2D | 232 | 32 | 554 | 3.062e-07 | 1.002e-06 | 5.893e-07 |
| 64 | FreeLIFE | 235 | 32 | 518 | 5.246e-07 | 1.125e-06 | 5.462e-07 |
| 64 | MooNMD | 289 | 32 | 634 | 4.507e-07 | 1.051e-06 | 5.168e-07 |

Every completed one-step row has zero remaining infeasible cells at the 1e-12 unit-cell moment threshold. The sum of each vector correction component is below 1e-13 m³. Feasibility can require changing several neighbouring cells. The error against the transported reference polygon can therefore increase, even when the closest repair minimizes the change from the original numerical update.

## Repeated moment transport at the same physical endpoint

Start once from native polygon areas and vector moments. Keep the MAC velocity fixed and divide the original trial duration into smaller steps. Rebuild signed face transfers from each new numerical state, apply the bounded-area update and repair the moments before the next step. Compare every run to the same independently traced polygons at the end of that duration. The last column is the largest cell moment magnitude excess during the run in unit-cell coordinates. The archive records roundoff-level area clipping separately.

| Cells per diameter | Group | Subcycles | End area L1 (cm²) | End moment L1 (m³) | Max moment excess |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 1 | 5.5609 | 2.135e-05 | 8.67e-19 |
| 16 | TP2D | 2 | 2.8199 | 8.795e-06 | 6.94e-18 |
| 16 | TP2D | 4 | 1.8751 | 5.595e-06 | 7.29e-18 |
| 16 | FreeLIFE | 1 | 8.0684 | 2.915e-05 | 3.47e-18 |
| 16 | FreeLIFE | 2 | 5.3780 | 1.901e-05 | 6.94e-18 |
| 16 | FreeLIFE | 4 | 4.5726 | 1.594e-05 | 4.37e-16 |
| 16 | MooNMD | 1 | 9.4397 | 2.43e-05 | 0 |
| 16 | MooNMD | 2 | 6.6363 | 1.524e-05 | 6.94e-18 |
| 16 | MooNMD | 4 | 5.6638 | 1.172e-05 | 8.2e-17 |
| 32 | TP2D | 1 | 1.4644 | 2.674e-06 | 6.94e-18 |
| 32 | TP2D | 2 | 0.7358 | 1.702e-06 | 6.94e-18 |
| 32 | TP2D | 4 | 0.4959 | 8.671e-07 | 4.88e-16 |
| 32 | FreeLIFE | 1 | 2.6920 | 4.15e-06 | 6.94e-18 |
| 32 | FreeLIFE | 2 | 2.0753 | 2.741e-06 | 6.94e-18 |
| 32 | FreeLIFE | 4 | 1.8693 | 2.224e-06 | 7.06e-16 |
| 32 | MooNMD | 1 | 1.8844 | 3.145e-06 | 6.94e-18 |
| 32 | MooNMD | 2 | 1.2117 | 2.052e-06 | 2.4e-17 |
| 32 | MooNMD | 4 | 1.0176 | 1.284e-06 | 3.36e-16 |
| 64 | TP2D | 1 | 0.3563 | 5.893e-07 | 2.91e-17 |
| 64 | TP2D | 2 | 0.1948 | 1.899e-07 | 5.28e-16 |
| 64 | TP2D | 4 | 0.1274 | 1.546e-07 | 6.98e-16 |
| 64 | FreeLIFE | 1 | 0.7472 | 5.462e-07 | 2.95e-17 |
| 64 | FreeLIFE | 2 | 0.6117 | 3.963e-07 | 4.24e-16 |
| 64 | FreeLIFE | 4 | 0.5516 | 3.379e-07 | 6.15e-16 |
| 64 | MooNMD | 1 | 0.6195 | 5.168e-07 | 2.85e-17 |
| 64 | MooNMD | 2 | 0.4230 | 2.731e-07 | 4.74e-16 |
| 64 | MooNMD | 4 | 0.3353 | 1.963e-07 | 6.15e-16 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 16 32 64 --repair-moments
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 16 32 64 --closest-repair
python scripts/verify_hysing_moment_subcycles.py "$FEATFLOW" --cpd 16 32 64 --subcycles 1 2 4
```
