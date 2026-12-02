# Flux balance on detached gas components

At the start of every accepted step identify the four-connected cells above the selected gas-fraction floor, excluding the largest component by gas area. Sum signed x and y phase influx, split compression and bounds redistribution on this fixed set. Then add the end-of-step gas in cells joining the detached set and subtract the gas in cells leaving it. These six contributions reproduce the change in the detached inventory. A cell can leave when a bridge reconnects it to the parent. The membership term depends on the chosen gas-fraction floor.

The table reports all areas in cm². Membership combines joining and departing cells. Split compression and bounds corrections are below the displayed precision. The archive retains both sources, gross membership contributions, the number of accepted steps, individual step closure maxima, and window residuals. [Detailed area budgets](artifacts/leg_hysing/detached_gas_balance.json) · [Independent endpoint comparison](HYSING-DETACHED-GAS-HISTORY.md)

| Cells per diameter | Face velocity | Time (s) | Gas floor | Initial | x influx | y influx | Membership | Final |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 16 | centre | 2–2.5 | 0.1 | 0.00 | 1.93 | -3.34 | 59.38 | 57.97 |
| 16 | centre | 2–2.5 | 0.5 | 0.00 | 4.53 | -6.35 | 30.75 | 28.93 |
| 16 | centre | 2.5–3 | 0.1 | 57.97 | 3.57 | -4.64 | 5.55 | 62.45 |
| 16 | centre | 2.5–3 | 0.5 | 28.93 | 5.52 | -6.80 | 13.62 | 41.28 |
| 16 | affine | 2–2.5 | 0.1 | 0.00 | 1.55 | -0.30 | 37.86 | 39.11 |
| 16 | affine | 2–2.5 | 0.5 | 0.00 | 2.35 | -0.18 | 30.46 | 32.64 |
| 16 | affine | 2.5–3 | 0.1 | 39.11 | -1.85 | 0.60 | 2.90 | 40.76 |
| 16 | affine | 2.5–3 | 0.5 | 32.64 | -0.66 | -2.51 | 0.00 | 29.47 |
| 32 | centre | 2–2.5 | 0.1 | 0.00 | -0.30 | -4.56 | 16.58 | 11.72 |
| 32 | centre | 2–2.5 | 0.5 | 0.00 | -2.12 | -0.48 | 8.79 | 6.19 |
| 32 | centre | 2.5–3 | 0.1 | 11.72 | -2.96 | -7.07 | 13.56 | 15.25 |
| 32 | centre | 2.5–3 | 0.5 | 6.19 | -0.84 | -0.66 | 2.63 | 7.32 |
| 32 | affine | 2–2.5 | 0.1 | 0.00 | -0.58 | -3.25 | 9.05 | 5.22 |
| 32 | affine | 2–2.5 | 0.5 | 0.00 | -0.96 | -0.23 | 3.66 | 2.47 |
| 32 | affine | 2.5–3 | 0.1 | 5.22 | -2.10 | -4.73 | 8.82 | 7.21 |
| 32 | affine | 2.5–3 | 0.5 | 2.47 | 0.26 | -1.86 | -0.87 | 0.00 |
| 64 | centre | 2–2.5 | 0.1 | 0.00 | 0.66 | -2.35 | 8.14 | 6.44 |
| 64 | centre | 2–2.5 | 0.5 | 0.00 | -0.60 | -0.03 | 4.87 | 4.24 |
| 64 | centre | 2.5–3 | 0.1 | 6.44 | -0.42 | -3.73 | 4.55 | 6.83 |
| 64 | centre | 2.5–3 | 0.5 | 4.24 | -0.04 | -1.05 | 1.79 | 4.95 |
| 64 | affine | 2–2.5 | 0.1 | 0.00 | 0.21 | -1.48 | 5.33 | 4.07 |
| 64 | affine | 2–2.5 | 0.5 | 0.00 | 0.52 | -1.24 | 3.27 | 2.55 |
| 64 | affine | 2.5–3 | 0.1 | 4.07 | -0.83 | -1.90 | 3.01 | 4.34 |
| 64 | affine | 2.5–3 | 0.5 | 2.55 | -0.98 | -0.80 | 1.94 | 2.70 |

At 32 cells in the affine arm the half-fraction mask contains 2.47 cm² at 2.5 s and none at 3 s. The budget attributes approximately −1.60 cm² to signed face transport and −0.87 cm² to net membership changes. The 0.1 mask ends with 7.21 cm². Over the same final half-second, the centre arm retains 7.32 cm² on the half-fraction mask. The reference terminal shapes provide endpoint areas only.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_detached_balance.py --cpd 16 32 64
python scripts/verify_hysing_detached_balance.py --cpd 16 32 64 --linear-face-flux
```
