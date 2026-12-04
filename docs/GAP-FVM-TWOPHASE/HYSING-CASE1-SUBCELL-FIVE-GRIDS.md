# Five-grid comparison of Case 1 trajectories and observations

Use the [Case 1 tank, materials and SI units](HYSING-CASE1-RESOLVED-FACE.md). Hold ELVIRA transport fixed and switch only the quadrature for the gas centroid and velocity from cell centres to gas polygon moments, keeping the resolved-face circular curvature rule, RT0 projection and baseline adaptive stepping. Each simulation starts from rest and ends at 3 s. Compare speed and centre height with the mean of three independent trajectories using a time-weighted RMS over 0.01–3 s. The last three columns give the area of the symmetric difference with each published terminal contour. Independent repeats agree byte for byte. Both observation methods produce identical time steps, area, circularity and terminal contours.

| Cells/diameter | Quadrature | Speed (mm/s) | Centre (mm) | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | centre | 6.10033 | 1.70326 | 171.5162 | 173.0739 | 173.1804 |
| 8 | polygon | 5.58017 | 1.56363 | 171.5162 | 173.0739 | 173.1804 |
| 16 | centre | 1.23289 | 2.20519 | 70.3318 | 86.0793 | 66.1161 |
| 16 | polygon | 1.48079 | 2.21687 | 70.3318 | 86.0793 | 66.1161 |
| 24 | centre | 0.72988 | 1.57171 | 43.2121 | 58.6482 | 39.4926 |
| 24 | polygon | 0.84046 | 1.57491 | 43.2121 | 58.6482 | 39.4926 |
| 32 | centre | 0.50651 | 1.23491 | 31.9274 | 46.4476 | 28.6762 |
| 32 | polygon | 0.56441 | 1.23631 | 31.9274 | 46.4476 | 28.6762 |
| 48 | centre | 0.27688 | 0.88232 | 21.8518 | 36.0244 | 18.7500 |
| 48 | polygon | 0.29706 | 0.88266 | 21.8518 | 36.0244 | 18.7500 |

On the 48-cell grid the polygon-integrated speed RMS is 1.371 times the reference spread (0.21662 mm/s RMS about the three-group mean). This spread describes disagreement among the references.

[case1_height_circular_resolved_extension_elvira_history_48](artifacts/leg_hysing/case1_height_circular_resolved_extension_elvira_history_48.json) · [case1_height_circular_resolved_extension_elvira_subcell_history_48](artifacts/leg_hysing/case1_height_circular_resolved_extension_elvira_subcell_history_48.json) · [case1_subcell_five_grid_external](artifacts/leg_hysing/case1_subcell_five_grid_external.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --observation-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_subcell_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --observation-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_subcell_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_24.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --observation-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_subcell_history_24.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_32.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --observation-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_subcell_history_32.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_48.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --observation-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_subcell_history_48.json"
jq -s . "$d/case1_height_circular_resolved_extension_elvira_history_8.json" "$d/case1_height_circular_resolved_extension_elvira_subcell_history_8.json" "$d/case1_height_circular_resolved_extension_elvira_history_16.json" "$d/case1_height_circular_resolved_extension_elvira_subcell_history_16.json" "$d/case1_height_circular_resolved_extension_elvira_history_24.json" "$d/case1_height_circular_resolved_extension_elvira_subcell_history_24.json" "$d/case1_height_circular_resolved_extension_elvira_history_32.json" "$d/case1_height_circular_resolved_extension_elvira_subcell_history_32.json" "$d/case1_height_circular_resolved_extension_elvira_history_48.json" "$d/case1_height_circular_resolved_extension_elvira_subcell_history_48.json" > /tmp/case1-transport-histories.json
python scripts/verify_hysing_trajectory_spread.py "$ref" /tmp/case1-transport-histories.json --check-against "$d/case1_subcell_five_grid_external.json"
```
