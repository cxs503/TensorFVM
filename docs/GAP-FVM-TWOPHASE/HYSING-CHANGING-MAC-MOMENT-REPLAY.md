# Phase moment replay during the last 0.05 s of Hysing Case 2

Advance the SI Case 2 solver with PLIC mass and momentum transport, implicit viscosity, AMG pressure and component-facet curvature from 1.5 s. At 2.95 s initialize a second gas field and its first moments from the solver's reconstructed half-planes. Transport this field with the bounded area flux and closest conservative moment repair using the velocity at the start of every solver step. The original PLIC field supplies the pressure and momentum feedback for both histories. The matched run measures the passive transport contribution on the same evolving flow.

Two independent comparisons answer different questions. Weighted material markers seeded from the same reconstructed gas follow the exact cellwise characteristics of each frozen step. Their subcell sampling changes the cellwise endpoint errors, so the table includes both marker densities. TP2D, FreeLIFE and MooNMD provide independently computed terminal contours at 3 s and include differences accumulated earlier in the flow. Area errors sum absolute differences over all cells. Moment errors sum absolute differences of both cell-centred first-moment components. [Reference coordinates and input hashes](artifacts/leg_hysing/changing_mac_moment_replay.json)

| Cells per diameter | Steps | Reference | PLIC area L1 (cm²) | Replay area L1 (cm²) | PLIC moment L1 (m³) | Replay moment L1 (m³) |
|---:|---:|---|---:|---:|---:|---:|
| 16 | 3 | 4 × 4 markers | 184.80 | 183.89 | 0.0005179 | 0.0005008 |
| 16 | 3 | 8 × 8 markers | 100.08 | 98.40 | 0.0002453 | 0.0002257 |
| 16 | 3 | TP2D | 231.76 | 233.38 | 0.0002231 | 0.0002248 |
| 16 | 3 | FreeLIFE | 257.86 | 260.94 | 0.0002954 | 0.0002888 |
| 16 | 3 | MooNMD | 183.88 | 188.50 | 0.000209 | 0.0002113 |
| 32 | 6 | 4 × 4 markers | 139.53 | 138.19 | 0.0002347 | 0.0002315 |
| 32 | 6 | 8 × 8 markers | 82.29 | 80.04 | 0.0001042 | 0.0001012 |
| 32 | 6 | TP2D | 87.81 | 86.46 | 3.936e-05 | 4.032e-05 |
| 32 | 6 | FreeLIFE | 181.55 | 180.16 | 7.601e-05 | 7.647e-05 |
| 32 | 6 | MooNMD | 90.74 | 90.36 | 4.504e-05 | 4.358e-05 |
| 64 | 17 | 4 × 4 markers | 138.25 | 137.38 | 0.0001212 | 0.0001208 |
| 64 | 17 | 8 × 8 markers | 75.91 | 75.23 | 4.841e-05 | 4.791e-05 |
| 64 | 17 | TP2D | 52.44 | 52.31 | 7.596e-06 | 7.699e-06 |
| 64 | 17 | FreeLIFE | 159.03 | 158.74 | 2.411e-05 | 2.405e-05 |
| 64 | 17 | MooNMD | 98.61 | 98.90 | 1.457e-05 | 1.461e-05 |

On the 16-grid run the replay reduces both errors against both marker samplings. Its area error increases against each of the three benchmark contours. At 32 cells per diameter the replay reduces area error against all three benchmark contours. At 64 it reduces area error for TP2D and FreeLIFE, while the MooNMD error rises from 98.61 to 98.90 cm². Both marker densities show reduced area and moment error at all three resolutions. This short history therefore supports a transport check and leaves the coupled breakup criterion open.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_history.py "$FEATFLOW" --cpd 16 --start 2.95 --subdivisions 4 8
```
