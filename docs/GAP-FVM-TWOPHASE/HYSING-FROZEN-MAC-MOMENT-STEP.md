# One-step phase moment balance on the terminal Hysing velocity field

Freeze the 3 s MAC field from Case 2 and place each independent native polygon into it. For this comparison each face has a single normal velocity, and the normal velocity inside a cell varies linearly along its own coordinate. Trace the polygon vertices and additional points along their edges with the cell-crossing characteristic integrator. Repeat with spacings of 1/4 and 1/8 of a cell to measure the change in the polygonal reference. Its finer cell integrals provide end-of-step areas and vector moments. The archive includes the proposed step, half step, quarter step, and the traced polygon's change in area. [All step sizes](artifacts/leg_hysing/frozen_mac_moment_step.json) · [Characteristic controls](HYSING-FROZEN-MAC-CHARACTERISTICS.md)

For each cell, difference the signed phase transfers on its four faces. For a first moment normal to a pair of faces, the moment arm is ±1/2 cell at each face. The tangential contribution uses the donor-centred moment in the swept material. The volume source in the moment equation is the integral of phase times the affine MAC velocity. It depends on the cell area and the first moment along that coordinate. Compare the initial-time source with the implicit trapezoidal source, which is a scalar linear solve for each moment component. [Signed face integration](HYSING-NATIVE-MOMENT-FACE-TRANSFERS.md)

The area limiter starts from a bounded donor-cell update. It applies one correction factor per shared face, using the budgets for the adjacent cells to gain and lose gas. The tangential correction uses the same factor. It conserves phase area in the sealed domain. A bounded area also constrains the magnitude of any possible vector moment. To check that constraint, compute the extremal single-cut moment in the direction of each updated moment and count excesses above 1e-12 in unit-cell coordinates. The trial retains these excesses for measurement.

| Cells per diameter | Group | Raw area L1 (cm²) | Limited area L1 (cm²) | Reference refinement L1 (cm²) | Initial-source moment increment L1 (m³) | Trapezoidal-source L1 (m³) | Infeasible cells, initial / trapezoidal |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 5.907 | 5.561 | 0.0000 | 3.08e-05 | 1.93e-05 | 128 / 64 |
| 16 | FreeLIFE | 9.018 | 8.068 | 0.3773 | 4.16e-05 | 2.97e-05 | 134 / 49 |
| 16 | MooNMD | 9.557 | 9.440 | 0.1475 | 3.82e-05 | 2.48e-05 | 120 / 56 |
| 32 | TP2D | 1.557 | 1.464 | 0.0000 | 3.67e-06 | 2.69e-06 | 210 / 127 |
| 32 | FreeLIFE | 2.804 | 2.692 | 0.0908 | 5e-06 | 4.02e-06 | 227 / 122 |
| 32 | MooNMD | 1.981 | 1.884 | 0.0639 | 4.24e-06 | 2.95e-06 | 228 / 140 |
| 64 | TP2D | 0.382 | 0.356 | 0.0026 | 4.45e-07 | 3.06e-07 | 375 / 232 |
| 64 | FreeLIFE | 0.769 | 0.747 | 0.0372 | 6.83e-07 | 5.25e-07 | 482 / 235 |
| 64 | MooNMD | 0.633 | 0.619 | 0.0185 | 5.92e-07 | 4.51e-07 | 446 / 289 |

At 16 cells on TP2D, the shared limiter removes 0.249 cm² of negative or over-capacity area to displayed precision. With the same bounded area, centring the source reduces the number of cells with infeasible phase moments from 128 to 64. A multistep solver needs an update that preserves both area and moment feasibility. The current comparison advances a single frozen step.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 16 32 64
```
