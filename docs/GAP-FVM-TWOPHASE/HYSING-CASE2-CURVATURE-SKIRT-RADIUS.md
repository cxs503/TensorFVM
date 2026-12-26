# Radial displacement of the Case 2 skirt with two donor weights

Use the [16-cell terminal fields](HYSING-CASE2-CURVATURE-SKIRT-PLACEMENT.md) at 3 s. For TP2D, the largest absolute change in bandwise error from switching weights occurred at 9/16–10/16 m. Clip the Youngs reconstruction and all three independent reference contours into 1, 4 and 16 equal vertical strips per grid cell across this band. Check the integrated gas areas against the archived bandwise overlap budgets. Fold about the tank centreline and normalize each distribution by its own gas area. W1 integrates the absolute difference in cumulative radial profiles. The signed radius column is reference minus simulated mean distance from the centreline. Positive values place the reference farther toward the wall. The dash indicates insufficient gas for normalization (area ≤ 1e−12 m²). Table values use 16 strips.

| Weight | Reference | Gas (cm²) | Reference gas (cm²) | Signed radius (mm) | Radial W1 (mm) |
|---|---|---:|---:|---:|---:|
| fraction_weight | TP2D | 19.9014 | 17.5682 | 11.1137 | 11.1137 |
| fraction_weight | FreeLIFE | 19.9014 | 21.7910 | 23.3121 | 23.3121 |
| fraction_weight | MooNMD | 19.9014 | 0.0000 | — | — |
| length_weight | TP2D | 21.7358 | 17.5682 | 13.4151 | 13.4151 |
| length_weight | FreeLIFE | 21.7358 | 21.7910 | 25.6135 | 25.6135 |
| length_weight | MooNMD | 21.7358 | 0.0000 | — | — |

[Strip refinement and field hashes](artifacts/leg_hysing/case2_curvature_weights_radial_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_radius.py "$ref" "$d" --resolved-curvature-weights --check-against "$d/case2_curvature_weights_radial_16.json"
```
