# Case 2 phase transport with common height/facet curvature and material momentum

Advance the same warm-start state from 2 to 3 s on common adaptive steps. Use height/facet curvature and separate material momentum transfers on both branches. One branch transports gas by native split PLIC. The other also advects cell first moments and uses them in the geometric phase fluxes. Its capillary force uses the volume fraction, just as in the native branch. The kinetic-energy comparison on the oscillating drop motivated this control. [Capillary mode energies](HYSING-CAPILLARY-MODE-ENERGY.md) · [Measurements, time brackets and source digests](artifacts/leg_hysing/height_phase_transport.json)

Compare the full gas field with the three original polygons. Use four-neighbour connectivity at half gas fraction for the left satellite. Its centroid uses the transported moments when available and reconstructed moments in native PLIC. A dash indicates an absent component. The areas are relative to the original TP2D satellite.

| Cells per diameter | Phase transport | Steps | TP2D L1 (cm²) | FreeLIFE L1 (cm²) | MooNMD L1 (cm²) | Left area (%) | Left Δy (mm) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | native_plic | 60 | 237.88 | 271.18 | 184.49 | 233.81 | +49.22 |
| 16 | phase_moments | 60 | 253.97 | 286.34 | 221.78 | 123.10 | +37.73 |
| 32 | native_plic | 121 | 80.26 | 177.56 | 94.05 | 15.97 | -14.79 |
| 32 | phase_moments | 121 | 166.80 | 212.41 | 149.92 | 14.81 | +17.25 |

## Error over the trajectory

Observe centroid and rise speed with the same gas-volume-weighted cell-centre rule on both branches. Circularity uses the half-fraction contour perimeter. The MooNMD file supplies zeros throughout its area column. Area comparisons use TP2D and FreeLIFE. The geometric MooNMD errors above use the independently supplied polygon. Compute RMS using the union of actual solver endpoints and the corresponding group's original observation times. On each interval integrate the square of the linearly interpolated error exactly. The archive includes the signed mean, largest signed discrepancy and its time, and terminal signed error.

| Cells per diameter | Phase transport | Group | Area RMS (cm²) | Circularity RMS | Height RMS (mm) | Rise-speed RMS (mm/s) |
|---:|---|---|---:|---:|---:|---:|
| 16 | native_plic | TP2D | 6.7348 | 0.0445 | 2.7129 | 10.4477 |
| 16 | native_plic | FreeLIFE | 6.8070 | 0.1366 | 5.8503 | 6.4556 |
| 16 | native_plic | MooNMD | — | 0.0982 | 2.1869 | 7.5536 |
| 16 | phase_moments | TP2D | 6.7348 | 0.0527 | 3.6228 | 8.5123 |
| 16 | phase_moments | FreeLIFE | 6.8070 | 0.1411 | 4.9448 | 8.1258 |
| 16 | phase_moments | MooNMD | — | 0.1012 | 3.1238 | 6.2401 |
| 32 | native_plic | TP2D | 3.6831 | 0.1391 | 2.0287 | 2.3833 |
| 32 | native_plic | FreeLIFE | 3.7554 | 0.2511 | 10.3648 | 9.2816 |
| 32 | native_plic | MooNMD | — | 0.2086 | 2.4194 | 3.7619 |
| 32 | phase_moments | TP2D | 3.6831 | 0.1604 | 0.0948 | 3.5254 |
| 32 | phase_moments | FreeLIFE | 3.7554 | 0.2663 | 8.4040 | 5.9251 |
| 32 | phase_moments | MooNMD | — | 0.2233 | 0.7686 | 1.7615 |

The range spanned by the three reference groups varies with time. Insert all crossings of the measured and reference segments before integrating the time spent inside the range and the RMS distance outside it. This range describes inter-code spread. The archive also holds out each published group and compares it with the other two on the same interval. The last column uses cm² for area, millimetres for height, mm/s for speed and unitless circularity.

| Cells per diameter | Phase transport | Observable | Time inside range (%) | RMS outside |
|---:|---|---|---:|---:|
| 16 | native_plic | area_m2 | 0.00 | 6.7320 |
| 16 | native_plic | circularity | 50.14 | 0.0369 |
| 16 | native_plic | centroid_y_m | 100.00 | 0.0000 |
| 16 | native_plic | rise_velocity_m_s | 61.16 | 5.4715 |
| 16 | phase_moments | area_m2 | 0.00 | 6.7320 |
| 16 | phase_moments | circularity | 40.04 | 0.0439 |
| 16 | phase_moments | centroid_y_m | 100.00 | 0.0000 |
| 16 | phase_moments | rise_velocity_m_s | 67.62 | 5.1202 |
| 32 | native_plic | area_m2 | 0.00 | 3.6803 |
| 32 | native_plic | circularity | 0.00 | 0.1328 |
| 32 | native_plic | centroid_y_m | 0.00 | 2.0287 |
| 32 | native_plic | rise_velocity_m_s | 46.66 | 1.7800 |
| 32 | phase_moments | area_m2 | 0.00 | 3.6803 |
| 32 | phase_moments | circularity | 0.00 | 0.1538 |
| 32 | phase_moments | centroid_y_m | 72.30 | 0.0600 |
| 32 | phase_moments | rise_velocity_m_s | 98.00 | 0.0400 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum > phase.json
python scripts/compare_hysing_momentum_history.py phase.json
```

At 16 cells per diameter the centroid lies within the reference range throughout the final second on both branches. The rise speed lies inside it for 61.16% of the interval with native PLIC and 67.62% with transported moments. Both branches begin this interval with 0.19702148 m² of gas. The analytic initial disk has area π(0.25 m)² = 0.19634954 m², a difference of 6.72 cm². The factory's four-by-four subcell initialization is shared by the two branches. The `--exact-disc` option repeats the entire warm start with disk/cell intersection areas.

On refinement from 16 to 32 cells per diameter, full-field area errors decrease against all three sources. At 32 cells the left component at half fraction contains only 15.97% of the original TP2D satellite area with PLIC and 14.81% with transported moments. The improved bulk rise speed and reduced terminal field error coexist with substantial missing detached gas at this threshold.

## Gas near the original satellite at 32 cells per diameter

Integrate every numerical gas fraction in a window enclosing the original terminal satellite, enlarged by zero, one or two area-equivalent satellite radii on all sides and rounded outwards to grid faces. Integrate the combined native polygons in precisely the same cells to include any nearby reference gas. Within each window integrate the positive and negative parts of the numerical-minus-reference gas fraction separately. The tight window and both expanded windows contain 11.05 cm² of original gas on the left side at this resolution.

| Method | Margin in radii | Numerical gas (cm²) | Missing (cm²) | Excess (cm²) | Gas in cells below half fraction (cm²) |
|---|---:|---:|---:|---:|---:|
| PLIC | 0 | 1.41 | 11.05 | 1.40 | 1.41 |
| PLIC | 2 | 4.90 | 11.05 | 4.90 | 3.14 |
| Phase moments | 0 | 5.70 | 7.04 | 1.69 | 4.07 |
| Phase moments | 2 | 8.27 | 7.04 | 4.26 | 6.63 |

The half-fraction component metric reports similarly small satellite areas for both branches. The all-fraction measurement distinguishes them. Even two radii beyond the native bounds, PLIC recovers only 4.90 cm² of local gas. The moment branch recovers 8.27 cm² there, of which 6.63 cm² lies below the segmentation threshold. Run the paired phase driver shown above with `--cpd 32` to reproduce these measurements for both satellites. [Window bounds, reference areas and both terminal balances](artifacts/leg_hysing/terminal_satellite_windows.json)
