# Sensitivity of Hysing interface feedback to start time and momentum flux

Branch from the same standard trajectory and compare the repaired phase-moment scheme with split PLIC using identical dual momentum transport. In the corrected variant, compute the unsplit donor velocity from the shared net phase mass transfers. Starting with that velocity, apply the bounded Lax–Wendroff corrections in both axis orders and average the two increments. Every correction uses a shared interior face flux and the neighbouring velocity bounds. A regression compares a compact profile with its exact oblique translation and checks momentum conservation, bounds and the error relative to the donor update.

Each row subtracts the matched PLIC error from the moment-transport error. Negative values indicate improvement. The skirt comprises gas below 0.8125 m. The archive includes both absolute errors, the standard solver branch, fragment inventories, pressure continuity and reference file hashes. [Absolute comparisons](artifacts/leg_hysing/coupled_feedback_windows.json) · [Short-window donor controls](HYSING-COUPLED-MOMENT-FEEDBACK.md)

| Cells per diameter | Branch time (s) | Steps to 3 s | Momentum | Reference | Change in full area L1 (cm²) | Change in skirt L1 (cm²) | Change in moment L1 (m³) |
|---:|---:|---:|---|---|---:|---:|---:|
| 16 | 2.95 | 3 | corrected | TP2D | +1.640 | -0.173 | +1.63e-06 |
| 16 | 2.95 | 3 | corrected | FreeLIFE | +3.146 | -0.302 | -6.56e-06 |
| 16 | 2.95 | 3 | corrected | MooNMD | +4.591 | +0.029 | +2.26e-06 |
| 32 | 2.95 | 6 | corrected | TP2D | -1.486 | -0.015 | +8.75e-07 |
| 32 | 2.95 | 6 | corrected | FreeLIFE | -1.585 | +0.201 | +3.77e-07 |
| 32 | 2.95 | 6 | corrected | MooNMD | -0.220 | -0.335 | -1.54e-06 |
| 16 | 2.50 | 23 | donor | TP2D | +26.982 | +3.549 | +1.5e-05 |
| 16 | 2.50 | 23 | donor | FreeLIFE | +23.801 | +1.628 | +1.65e-05 |
| 16 | 2.50 | 23 | donor | MooNMD | +10.578 | -9.734 | +1.78e-05 |
| 32 | 2.50 | 57 | donor | TP2D | +14.495 | -5.149 | +1.01e-05 |
| 32 | 2.50 | 57 | donor | FreeLIFE | -4.171 | -2.150 | +9.08e-06 |
| 32 | 2.50 | 57 | donor | MooNMD | +2.872 | -0.415 | +1.29e-06 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.95 --corrected-momentum
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.5
```
