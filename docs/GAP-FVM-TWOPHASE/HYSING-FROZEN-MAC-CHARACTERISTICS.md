# Frozen MAC characteristics in the Case 2 breakup flow

Switch to component curvature at 1.5 s with flux-corrected PLIC momentum and implicit stress. At 2 s put a weighted marker at the centroid of each gas intersection with an m × m subcell partition. Advect two copies with identical projected MAC field histories through 3 s. The midpoint copy uses one midpoint step per solver step. The other integrates the normal-linear velocity separately along each coordinate of a cell. Solve the affine scalar ODE up to the first face crossing, switch to the incident downstream cell and integrate the remaining time. The normal speed is shared on a face. Tangential speed can jump.

Very small orbits near a MAC vertex can require many events in a single solver step. Unresolved zero-time corner events or a step exceeding the documented code event budget continue by midpoint for the remaining time. A marker stays flagged thereafter. The final column is the total area of all flagged markers through 3 s and bounds their possible contribution to a skirt or polygon-membership error. Analytic regressions use exact cross-cell passage times, oblique strain, stagnation and a tiny circulating orbit.

| Cells per diameter | Subdivisions per axis | PLIC skirt (cm²) | Characteristic skirt (cm²) | Midpoint skirt (cm²) | RMS path difference (mm) | Characteristic skirt inside TP2D (%) | Flagged area (m²) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 62.639 | 73.477 | 73.477 | 9.317 | 0.00 | 3.25e-19 |
| 16 | 4 | 62.639 | 77.432 | 77.432 | 12.034 | 12.94 | 3.25e-19 |
| 16 | 8 | 62.639 | 74.416 | 74.415 | 12.027 | 14.98 | 3.25e-19 |
| 32 | 2 | 16.301 | 22.403 | 22.403 | 5.259 | 15.37 | 1.08e-19 |
| 32 | 4 | 16.301 | 23.037 | 23.121 | 5.052 | 27.15 | 1.08e-19 |
| 32 | 8 | 16.301 | 24.125 | 24.039 | 5.588 | 25.36 | 1.08e-19 |
| 64 | 2 | 7.036 | 9.066 | 9.863 | 8.066 | 15.76 | 0.00e+00 |
| 64 | 4 | 7.036 | 10.424 | 10.640 | 8.452 | 12.91 | 0.00e+00 |
| 64 | 8 | 7.036 | 11.288 | 11.096 | 8.017 | 11.42 | 0.00e+00 |

At 32 cells and four subdivisions per axis, the characteristic and midpoint skirt areas differ by 0.084 cm². The characteristic result exceeds the coupled PLIC inventory by 6.74 cm². For the same run the RMS difference of individual marker positions is 5.05 mm. At 64 cells the PLIC skirt is 7.04 cm². Eight subdivisions per axis give 11.29 cm² of material below the skirt cut, of which 11.42% lies inside the original TP2D region. Four subdivisions give 10.42 cm² and 12.91% respectively. The 64-cell runs require zero flagged marker area. Subdivisions also affect intersection with the small original satellite polygons. The archive includes all three groups, the total amount of deposited gas above cell capacity, and the mixed-cell difference from centred PLIC first moments. Binning weighted points gives a spatial quadrature estimate which can locally exceed unit volume fraction. [Snapshots and original polygon membership](artifacts/leg_hysing/frozen_mac_characteristics.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_mac_characteristics.py "$FEATFLOW" --cpd 16 32 64 --subdivisions 2 4 8
```
