# Coupled phase-moment transport at the end of Case 2

Start all three branches at the same 2.95 s solver checkpoint, initialized with the standard Case 2 material properties, component-facet curvature from 1.5 s and a PLIC/FCT history. Each branch advances its own velocity, viscosity, surface force, pressure and phase until 3 s. At every step all three take the smallest of their stable time steps. Compare with the original TP2D, FreeLIFE and MooNMD contours. The independent reference includes trajectory errors accumulated before the common checkpoint. [SI reference and checksums, absolute errors and conservation measurements](artifacts/leg_hysing/coupled_moment_feedback.json)

The baseline uses the original split PLIC and flux-corrected momentum transport. The donor control keeps split PLIC and uses unsplit first-order donor momentum. The third branch uses the same donor momentum scheme and transports phase area and both first moments, with the conservative repair. The two donor branches pass their actual limited gas transfers to the momentum update. Each face's liquid transfer is the total volume transfer minus its gas transfer. Adjacent mass transfers are averaged onto the staggered velocity control volumes. The velocity increment sums incoming mass multiplied by the donor velocity difference and divides by the updated dual-cell density. A cell-by-cell regression checks the result against an independent conservative momentum balance. The solver then applies viscous, pressure, gravity and surface forces with the updated material fields.

| Cells per diameter | Steps | Reference | Baseline area L1 (cm²) | Donor control (cm²) | Moments (cm²) | Baseline moment L1 (m³) | Donor control (m³) | Moments (m³) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | 3 | TP2D | 231.76 | 231.70 | 233.33 | 0.0002231 | 0.000223 | 0.0002242 |
| 16 | 3 | FreeLIFE | 257.86 | 257.71 | 260.77 | 0.0002954 | 0.0002954 | 0.0002882 |
| 16 | 3 | MooNMD | 183.88 | 184.04 | 188.50 | 0.000209 | 0.0002089 | 0.0002107 |
| 32 | 6 | TP2D | 87.81 | 87.49 | 86.14 | 3.936e-05 | 3.945e-05 | 4.023e-05 |
| 32 | 6 | FreeLIFE | 181.55 | 181.24 | 179.93 | 7.601e-05 | 7.612e-05 | 7.648e-05 |
| 32 | 6 | MooNMD | 90.74 | 90.50 | 90.30 | 4.504e-05 | 4.51e-05 | 4.342e-05 |
| 64 | 17 | TP2D | 52.44 | 52.40 | 52.22 | 7.596e-06 | 7.597e-06 | 7.671e-06 |
| 64 | 17 | FreeLIFE | 159.03 | 158.87 | 158.52 | 2.411e-05 | 2.411e-05 | 2.408e-05 |
| 64 | 17 | MooNMD | 98.61 | 98.79 | 98.99 | 1.457e-05 | 1.46e-05 | 1.467e-05 |

At 16 cells per diameter the coupled moment branch increases the terminal area error against all three reference contours relative to the matched donor control. Only FreeLIFE has a lower moment error on this mesh. The measured projected velocities differ between the three branches. The diagnostic remains experimental.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2.95
```

## Terminal skirt and detached gas

The skirt occupies the part of the domain below 0.8125 m. For cell averages the overlap sums the smaller gas fraction in each cell and the union sums the larger. The Jaccard index divides the overlap by that union. The area L1 includes both excess and missing gas. The baseline, donor control and moment solver have separate velocity histories.

| Cells per diameter | Reference | Reference skirt (cm²) | Baseline L1 (cm²) | Donor L1 | Moments L1 | Baseline Jaccard | Donor | Moments |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 22.052 | 71.805 | 71.758 | 71.584 | 0.082 | 0.083 | 0.084 |
| 16 | FreeLIFE | 51.906 | 59.155 | 59.021 | 58.718 | 0.319 | 0.320 | 0.322 |
| 16 | MooNMD | 22.031 | 58.089 | 58.255 | 58.287 | 0.186 | 0.185 | 0.185 |
| 32 | TP2D | 22.052 | 38.298 | 38.299 | 38.288 | 0.001 | 0.001 | 0.001 |
| 32 | FreeLIFE | 51.906 | 64.135 | 64.158 | 64.361 | 0.031 | 0.031 | 0.029 |
| 32 | MooNMD | 22.031 | 34.502 | 34.452 | 34.137 | 0.053 | 0.053 | 0.058 |
| 64 | TP2D | 22.052 | 29.056 | 29.056 | 29.091 | 0.001 | 0.001 | 0.001 |
| 64 | FreeLIFE | 51.906 | 58.643 | 58.642 | 58.571 | 0.003 | 0.003 | 0.003 |
| 64 | MooNMD | 22.031 | 28.771 | 28.771 | 28.750 | 0.005 | 0.005 | 0.006 |

For each field and gas fraction threshold, count face-connected components and integrate gas in every component except the largest. Each entry gives the total component count followed by detached area in cm². Subthreshold gas is tracked in the JSON archive. The same observation is applied to the published outlines after projecting them onto the solver grid.

| Cells per diameter | Field | 1% threshold | 10% threshold | 50% threshold |
|---:|---|---:|---:|---:|
| 16 | TP2D | 3 / 21.95 | 3 / 20.48 | 3 / 16.46 |
| 16 | FreeLIFE | 1 / 0.00 | 3 / 41.99 | 3 / 10.50 |
| 16 | MooNMD | 1 / 0.00 | 1 / 0.00 | 1 / 0.00 |
| 16 | baseline | 3 / 62.45 | 3 / 62.45 | 3 / 41.28 |
| 16 | plic_donor | 3 / 62.45 | 3 / 62.45 | 3 / 41.31 |
| 16 | moments | 3 / 62.42 | 3 / 62.42 | 3 / 41.14 |
| 32 | TP2D | 4 / 22.03 | 3 / 21.38 | 3 / 19.60 |
| 32 | FreeLIFE | 3 / 46.53 | 3 / 45.59 | 3 / 31.20 |
| 32 | MooNMD | 1 / 0.00 | 3 / 18.81 | 3 / 8.64 |
| 32 | baseline | 8 / 17.26 | 8 / 14.96 | 3 / 7.32 |
| 32 | plic_donor | 8 / 17.26 | 8 / 14.95 | 3 / 7.32 |
| 32 | moments | 8 / 17.27 | 10 / 15.61 | 3 / 7.46 |
| 64 | TP2D | 6 / 22.17 | 4 / 21.99 | 3 / 20.33 |
| 64 | FreeLIFE | 3 / 46.55 | 3 / 46.04 | 6 / 40.50 |
| 64 | MooNMD | 1 / 0.00 | 1 / 0.00 | 5 / 12.58 |
| 64 | baseline | 7 / 7.16 | 5 / 6.85 | 3 / 4.95 |
| 64 | plic_donor | 7 / 7.16 | 5 / 6.85 | 3 / 4.95 |
| 64 | moments | 7 / 7.13 | 5 / 6.84 | 3 / 4.90 |
