# Static bubble equilibrium after eight coupled steps

The circular gas region, Case 2 material constants, fitted pressure jump and analytic σ/R are defined in the [single-step comparison](HYSING-MOMENT-FACET-CURVATURE.md). Repeat the projected update with zero gravity for eight steps. The three numerical arms transport the gas area and both moments with the same limited flux, use identical donor momentum transport, and feed their densities and surface forces into their own pressure solves. All branches advance with the smallest stable step among them. Times differ across mesh sizes. Speed is the maximum absolute face velocity attained during any of the eight steps. Shape L1 sums the absolute gas fraction difference from the initial circle multiplied by the cell area. [Full equilibrium measurements](artifacts/leg_hysing/eight_step_moment_capillarity.json)

The known-curvature control supplies analytic surface tension. ELVIRA infers the facet direction from cell volume fractions. The direct moment variant fits a half-plane to the transported first moment direction. The aligned variant blends the ELVIRA direction with the moment direction using their squared positive dot product, then normalizes the result before fitting curvature. An opposed moment receives zero weight. Each scheme measures the fitted pressure against the current gas fraction.

| Cells per side | End time (s) | Curvature | Final pressure jump error (%) | Peak speed (m/s) | Final shape L1 (cm²) |
|---:|---:|---|---:|---:|---:|
| 32 | 0.19912 | known | 0 | 4.0251e-17 | 1.0419e-14 |
| 32 | 0.19912 | elvira | 0.70664 | 0.0023741 | 0.65661 |
| 32 | 0.19912 | moments | 36.481 | 0.013934 | 4.6481 |
| 32 | 0.19912 | aligned | 0.042872 | 0.0001128 | 0.020131 |
| 64 | 0.07040 | known | 0 | 2.5246e-17 | 3.4396e-15 |
| 64 | 0.07040 | elvira | 0.69446 | 0.0012952 | 0.13199 |
| 64 | 0.07040 | moments | 29.763 | 0.015104 | 0.82662 |
| 64 | 0.07040 | aligned | 0.016645 | 2.7858e-05 | 0.0026828 |
| 128 | 0.02489 | known | 0 | 1.469e-17 | 1.8899e-15 |
| 128 | 0.02489 | elvira | 0.86521 | 0.00062536 | 0.012239 |
| 128 | 0.02489 | moments | 26.837 | 0.019982 | 0.26368 |
| 128 | 0.02489 | aligned | 0.0043958 | 7.9161e-06 | 0.00024768 |

On the 32 grid the direct moment method loses the initial equilibrium accuracy over the eight steps. The first-step circle result alone therefore understates the accumulated pressure and shape error.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_facet_moment_curvature.py --pressure-step --steps 8 --cells 32 64 128 --vertices 4096
```

## Equal physical time

Repeat the static test with a final truncated step on every mesh to reach exactly 0.07 s. Use `--end-time .07` in place of `--steps 8`.

| Cells per side | Steps | Curvature | Pressure error (%) | Peak speed (m/s) | Final shape L1 (cm²) |
|---:|---:|---|---:|---:|---:|

| 32 | 3 | known | 0 | 3.0431e-17 | 1.0419e-14 |
| 32 | 3 | elvira | 0.71815 | 0.0011684 | 0.082256 |
| 32 | 3 | moments | 26.773 | 0.006149 | 0.25405 |
| 32 | 3 | aligned | 0.071177 | 4.3897e-05 | 0.0024557 |
| 64 | 8 | known | 0 | 2.5246e-17 | 3.4396e-15 |
| 64 | 8 | elvira | 0.69458 | 0.001292 | 0.13077 |
| 64 | 8 | moments | 29.696 | 0.015104 | 0.81571 |
| 64 | 8 | aligned | 0.016657 | 2.7783e-05 | 0.0026581 |
| 128 | 23 | known | 0 | 1.4822e-17 | 1.8899e-15 |
| 128 | 23 | elvira | 0.63688 | 0.00072678 | 0.052388 |
| 128 | 23 | moments | 23.177 | 0.035951 | 1.3935 |
| 128 | 23 | aligned | 0.0037635 | 1.0908e-05 | 0.0011036 |

[Measurements](artifacts/leg_hysing/aligned_pressure_common_time.json)

## Rising bubble with aligned capillary forces

Apply the same directional weighting to the Case 2 moment feedback branch from 2.95 to 3 s. Each run evaluates full area, skirt and first moments against the original contours. Use `scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --aligned-moment-curvature` to reproduce. The matched baseline and donor controls are archived for each run. [ELVIRA and direct moment results](HYSING-MOMENT-FACET-CURVATURE.md)

| Cells per diameter | Group | Full area L1 (cm²) | Skirt L1 (cm²) | Moment L1 (m³) |
|---:|---|---:|---:|---:|

| 16 | TP2D | 233.3582 | 71.5916 | 0.00022411 |
| 16 | FreeLIFE | 260.7383 | 58.6941 | 0.0002882 |
| 16 | MooNMD | 188.5885 | 58.3914 | 0.00021058 |
| 32 | TP2D | 86.0964 | 38.2808 | 4.0268e-05 |
| 32 | FreeLIFE | 179.8514 | 64.3318 | 7.636e-05 |
| 32 | MooNMD | 90.1681 | 34.1381 | 4.3232e-05 |
| 64 | TP2D | 52.1530 | 29.1182 | 7.6593e-06 |
| 64 | FreeLIFE | 158.6249 | 58.6956 | 2.4036e-05 |
| 64 | MooNMD | 99.1661 | 28.7515 | 1.459e-05 |

[Measurements](artifacts/leg_hysing/aligned_capillary_hysing.json)
