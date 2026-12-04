# Circular height curvature in the moving Case 2 bubble

Release a 0.5 m bubble in the 1 × 2 m tank, gravity 0.98 m/s², liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, surface tension 1.96 N/m. Keep the full-grid PLIC transport, balanced CSF, mixed-cell weighting and material momentum fixed. Switch the valid height graph between the three-column difference and the circular fit; both retain the parabolic facet fallback. Use independent stable steps. Reproduce each run from rest twice and check the original TP2D, FreeLIFE and MooNMD hashes. Score speed against the reference mean over 0.01–3 s; at 3 s average the symmetric area differences over all three contours. The skirt measurement clips each contour at y = 13/16 m.

| Cells/diameter | Method | Speed RMS (mm/s) | Full bubble difference (cm²) | Skirt difference (cm²) |
|---:|---|---:|---:|---:|
| 8 | height_parabola | 21.71463 | 611.72591 | 253.57003 |
| 8 | height_circular | 22.11737 | 610.37508 | 254.86533 |
| 16 | height_parabola | 4.12451 | 250.32911 | 74.16806 |
| 16 | height_circular | 4.10917 | 248.68108 | 74.06638 |

[Analytical curvature and pressure](HYSING-CIRCULAR-HEIGHT-CURVATURE.md) · [circular_height_weighted_histories](artifacts/leg_hysing/circular_height_weighted_histories.json) · [circular_height_weighted_speeds](artifacts/leg_hysing/circular_height_weighted_speeds.json) · [circular_height_weighted_shapes](artifacts/leg_hysing/circular_height_weighted_shapes.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 8 --end 3 --terminal-shape --curvature height_parabola --mixed-cell-weighting --check-against "$d/circular_height_weighted_histories.json"
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 8 --end 3 --terminal-shape --curvature height_circular --mixed-cell-weighting --check-against "$d/circular_height_weighted_histories.json"
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 16 --end 3 --terminal-shape --curvature height_parabola --mixed-cell-weighting --check-against "$d/circular_height_weighted_histories.json"
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 16 --end 3 --terminal-shape --curvature height_circular --mixed-cell-weighting --check-against "$d/circular_height_weighted_histories.json"
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/circular_height_weighted_histories.json" --check-against "$d/circular_height_weighted_speeds.json"
python scripts/verify_hysing_polygon_consensus.py "$ref" "$d/circular_height_weighted_histories.json" --check-against "$d/circular_height_weighted_shapes.json"
```
