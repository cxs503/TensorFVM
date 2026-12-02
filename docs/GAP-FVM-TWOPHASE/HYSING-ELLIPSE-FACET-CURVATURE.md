# Facet fit radius for an elongated gas interface

A fit over 3 × 3 cells follows faster spatial changes in curvature than the standard 5 × 5 fit. The number of contributing facets also decreases. Compare both radii with volume-fraction normals (ELVIRA) and with volume-aligned moment normals. Both radii retain the same enclosed-component criterion and divergence fallback. Select the smaller radius in the solver with `TwoPhaseConfig(csf_curvature="component_facet", csf_facet_radius=1)`.

Use an ellipse centred at (0.487, 0.493) m with major semiaxis 0.28 m, vary its minor semiaxis, and rotate it in the unit square. The code finds all Cartesian face crossings of the exact parametric ellipse. Between consecutive crossings, quadrature integrates arc length and the tangent turning angle. The signed reference curvature for exterior liquid is the negative turning angle divided by arc length within each cell. The independently polygon-clipped field supplies areas and first moments. The error sums absolute cell-curvature errors weighted by exact arc length and divides by the total turning angle of 2π. All table entries are percentages. [Full results and coupled endpoint inventories](artifacts/leg_hysing/ellipse_facet_curvature.json)

| Cells per side | Axis ratio | Angle (degrees) | ELVIRA 5 × 5 | Aligned 5 × 5 | ELVIRA 3 × 3 | Aligned 3 × 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 2.150 | 0.060 | 4.681 | 0.136 |
| 32 | 1 | 31 | 2.150 | 0.060 | 4.681 | 0.136 |
| 32 | 2 | 0 | 13.729 | 11.956 | 8.785 | 4.813 |
| 32 | 2 | 31 | 10.624 | 7.525 | 11.052 | 3.213 |
| 32 | 4 | 0 | 45.722 | 44.090 | 38.650 | 27.783 |
| 32 | 4 | 31 | 39.188 | 40.138 | 35.236 | 22.355 |
| 64 | 1 | 0 | 1.371 | 0.025 | 3.357 | 0.062 |
| 64 | 1 | 31 | 1.371 | 0.025 | 3.357 | 0.062 |
| 64 | 2 | 0 | 5.237 | 4.237 | 4.792 | 1.623 |
| 64 | 2 | 31 | 4.788 | 2.817 | 5.712 | 1.359 |
| 64 | 4 | 0 | 33.301 | 27.535 | 19.835 | 10.804 |
| 64 | 4 | 31 | 24.468 | 20.401 | 25.614 | 9.963 |
| 128 | 1 | 0 | 1.269 | 0.012 | 3.179 | 0.028 |
| 128 | 1 | 31 | 1.269 | 0.012 | 3.179 | 0.028 |
| 128 | 2 | 0 | 2.209 | 1.264 | 4.464 | 0.634 |
| 128 | 2 | 31 | 2.358 | 0.882 | 3.886 | 0.475 |
| 128 | 4 | 0 | 14.911 | 13.470 | 9.127 | 5.616 |
| 128 | 4 | 31 | 12.013 | 8.763 | 11.746 | 3.742 |

The compact fit reduces the aligned-moment error on the elongated ellipses in these runs. On circles the broader fit has the lower aligned-moment error. The comparison includes both orientations and all three resolutions.

## Coupled Hysing Case 2

Compare matched runs from 2.95 to 3 s with transported moments, aligned facet normals and donor momentum. Only the curvature fit radius in the moment branch changes. Values are absolute L1 area errors against each original contour.

| Cells per diameter | Reference | Full 5 × 5 (cm²) | Full 3 × 3 (cm²) | Skirt 5 × 5 (cm²) | Skirt 3 × 3 (cm²) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 233.3582 | 233.2928 | 71.5916 | 71.5872 |
| 16 | FreeLIFE | 260.7383 | 260.6408 | 58.6941 | 58.6714 |
| 16 | MooNMD | 188.5885 | 188.6236 | 58.3914 | 58.4356 |
| 32 | TP2D | 86.0964 | 86.0609 | 38.2808 | 38.2853 |
| 32 | FreeLIFE | 179.8514 | 180.1090 | 64.3318 | 64.4174 |
| 32 | MooNMD | 90.1681 | 90.1340 | 34.1381 | 34.1374 |
| 64 | TP2D | 52.1530 | 52.2575 | 29.1182 | 29.1205 |
| 64 | FreeLIFE | 158.6249 | 158.5986 | 58.6956 | 58.6102 |
| 64 | MooNMD | 99.1661 | 99.0682 | 28.7515 | 28.7546 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_facet_curvature.py
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --aligned-moment-curvature --facet-radius 1
```
