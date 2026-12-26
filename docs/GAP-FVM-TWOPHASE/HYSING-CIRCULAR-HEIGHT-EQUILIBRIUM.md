# Coupled static equilibrium of a circular-height CSF interface

Remove gravity from the Hysing Case 2 materials and release an exact radius 0.25 m gas disc from rest in the 1 × 2 m tank. Use material momentum, conservative viscous stress, harmonic vertex viscosity and mixed-cell-weighted CSF forces. The independent Young–Laplace reference is 1.96/0.25 = 7.84 Pa gas above liquid, and the reference velocity is zero. Use 40 steps of 0.125 ms. Compare the mean pressure in pure gas and liquid masks at 5 ms. The instantaneous speed is the maximum absolute face component on that step. The window peak is the largest such value across all 40 steps. Reproduce each entry twice and check gas area change, including a zero-surface-tension control at 16 cells.

| Cells/diameter | Centre offset in cells | Curvature | End pressure error (Pa) | End max speed (mm/s) | Window peak (mm/s) |
|---:|---|---|---:|---:|---:|
| 8 | [0.0, 0.0] | height_parabola | +0.3351616 | 0.02357165 | 0.02357165 |
| 8 | [0.0, 0.0] | height_circular | +0.1866978 | 0.037201 | 0.037201 |
| 8 | [0.25, 0.375] | height_parabola | +0.2872368 | 0.01568487 | 0.01568487 |
| 8 | [0.25, 0.375] | height_circular | +0.06648874 | 0.02651627 | 0.02651627 |
| 16 | [0.0, 0.0] | height_parabola | +0.06313822 | 0.004342206 | 0.004342206 |
| 16 | [0.0, 0.0] | height_circular | +0.004253863 | 0.001517492 | 0.001517492 |
| 16 | [0.25, 0.375] | height_parabola | +0.06730412 | 0.009253298 | 0.009253298 |
| 16 | [0.25, 0.375] | height_circular | +0.005484402 | 0.01087358 | 0.01087358 |
| 32 | [0.0, 0.0] | height_parabola | +0.01534454 | 0.00142154 | 0.00142154 |
| 32 | [0.0, 0.0] | height_circular | +1.370595e-09 | 2.770906e-09 | 2.770906e-09 |
| 32 | [0.25, 0.375] | height_parabola | +0.01546251 | 0.001715014 | 0.001715014 |
| 32 | [0.25, 0.375] | height_circular | -2.627353e-09 | 9.283266e-08 | 9.283266e-08 |

[Initial force errors](HYSING-CIRCULAR-HEIGHT-CURVATURE.md) · [Pressure, velocity and area measurements](artifacts/leg_hysing/circular_height_equilibrium.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_circular_equilibrium.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/circular_height_equilibrium.json
```
