# Does the moving skirt improve at 24 cells per diameter?

Release a 0.5 m bubble in the 1 × 2 m tank, gravity 0.98 m/s², liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, surface tension 1.96 N/m. Keep the full-grid PLIC transport, balanced CSF, mixed-cell weighting and material momentum fixed. Keep circular curvature on supported height graphs. Compare the ordinary parabolic fallback with a single-face extension from neighbouring mixed graph cells. The extension requires aligned interface normals. Use independent stable steps. Reproduce each run from rest twice and check the original TP2D, FreeLIFE and MooNMD hashes. Score speed against the reference mean over 0.01–3 s; at 3 s average the symmetric area differences over all three contours. The skirt measurement clips each contour at y = 13/16 m.

| Cells/diameter | Method | Speed RMS (mm/s) | Full bubble difference (cm²) | Skirt difference (cm²) |
|---:|---|---:|---:|---:|
| 8 | height_circular | 22.11737 | 610.37508 | 254.86533 |
| 8 | height_circular_extended | 22.26404 | 598.56792 | 265.26224 |
| 16 | height_circular | 4.10917 | 248.68108 | 74.06638 |
| 16 | height_circular_extended | 4.31493 | 245.70613 | 69.01318 |
| 24 | height_circular | 2.39932 | 196.71882 | 49.71509 |
| 24 | height_circular_extended | 2.58719 | 183.46756 | 47.82625 |

The three-group consensus gives a minimum possible mean symmetric difference. Constraining the candidate skirt to the simulated area adds a second penalty. The remaining excess measures how that area is placed. Values sum to the observed mean skirt error. [Original 8/16-cell histories and comparison](HYSING-EXTENDED-ARC-TRAJECTORIES.md).

| Cells/diameter | Curvature | Reference floor (cm²) | Area penalty (cm²) | Placement excess (cm²) |
|---:|---|---:|---:|---:|
| 8 | height_circular | 27.86158 | 189.52600 | 37.47775 |
| 8 | height_circular_extended | 27.86158 | 199.85993 | 37.54073 |
| 16 | height_circular | 27.86158 | 10.73386 | 35.47093 |
| 16 | height_circular_extended | 27.86158 | 10.87209 | 30.27950 |
| 24 | height_circular | 27.86158 | 5.58948 | 16.26403 |
| 24 | height_circular_extended | 27.86158 | 4.59492 | 15.36975 |

[Analytical curvature and pressure](HYSING-CIRCULAR-HEIGHT-EXTENSION.md) · [extended_arc_weighted_24_histories](artifacts/leg_hysing/extended_arc_weighted_24_histories.json) · [extended_arc_weighted_24_speeds](artifacts/leg_hysing/extended_arc_weighted_24_speeds.json) · [extended_arc_weighted_24_shapes](artifacts/leg_hysing/extended_arc_weighted_24_shapes.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 24 --end 3 --terminal-shape --curvature height_circular --mixed-cell-weighting --check-against "$d/extended_arc_weighted_24_histories.json"
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 24 --end 3 --terminal-shape --curvature height_circular_extended --mixed-cell-weighting --check-against "$d/extended_arc_weighted_24_histories.json"
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/extended_arc_weighted_24_histories.json" --check-against "$d/extended_arc_weighted_24_speeds.json"
python scripts/verify_hysing_polygon_consensus.py "$ref" "$d/extended_arc_weighted_24_histories.json" --check-against "$d/extended_arc_weighted_24_shapes.json"
```
