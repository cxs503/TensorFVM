# Least-squares interface reconstruction in Hysing Case 1

Use the [Case 1 tank, materials and SI units](HYSING-CASE1-RESOLVED-FACE.md). Change the volume-fraction transport normal from ELVIRA to LVIRA, keeping the resolved-face circular curvature rule, RT0 projection and baseline adaptive stepping. Each simulation starts from rest and ends at 3 s. Compare speed and centre height with the mean of three independent trajectories using a time-weighted RMS over 0.01–3 s. The last three columns give the area of the symmetric difference with each published terminal contour. Both LVIRA runs were repeated independently at each resolution. The archive includes both repetitions’ common output.

| Cells/diameter | Transport | Speed (mm/s) | Centre (mm) | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | elvira | 6.10033 | 1.70326 | 171.5162 | 173.0739 | 173.1804 |
| 8 | lvira | 5.18355 | 1.45734 | 161.3199 | 163.0851 | 162.7178 |
| 16 | elvira | 1.23289 | 2.20519 | 70.3318 | 86.0793 | 66.1161 |
| 16 | lvira | 1.26941 | 2.19694 | 70.4166 | 86.1764 | 66.1985 |

[case1_height_circular_resolved_extension_lvira_history_8](artifacts/leg_hysing/case1_height_circular_resolved_extension_lvira_history_8.json) · [case1_height_circular_resolved_extension_lvira_history_16](artifacts/leg_hysing/case1_height_circular_resolved_extension_lvira_history_16.json) · [case1_lvira_external](artifacts/leg_hysing/case1_lvira_external.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --check-against "$d/case1_height_circular_resolved_extension_lvira_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/case1_height_circular_resolved_extension_elvira_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --check-against "$d/case1_height_circular_resolved_extension_lvira_history_16.json"
jq -s . "$d/case1_height_circular_resolved_extension_elvira_history_8.json" "$d/case1_height_circular_resolved_extension_lvira_history_8.json" "$d/case1_height_circular_resolved_extension_elvira_history_16.json" "$d/case1_height_circular_resolved_extension_lvira_history_16.json" > /tmp/case1-transport-histories.json
python scripts/verify_hysing_trajectory_spread.py "$ref" /tmp/case1-transport-histories.json --check-against "$d/case1_lvira_external.json"
```
