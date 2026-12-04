# Transport reconstruction in high-density-ratio Hysing Case 2

Keep the [Case 2 SI materials and resolved-face curvature implementation](HYSING-RESOLVED-FACE-16.md), changing the normal used in geometric volume-fraction transport from Youngs to ELVIRA. Independently evolve from rest on each mesh to 3 s. Compare rise velocity to the three reference trajectories averaged over groups, using time-weighted RMS from 0.01 to 3 s. At 3 s clip all contours below 13/16 m and take their symmetric area differences. The per-group areas retain the spread between published skirt outlines. Each new run was independently repeated.

| Cells/diameter | Transport normal | Speed RMS (mm/s) | Mean skirt (cm²) | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | youngs | 16.40749 | 176.93261 | 157.07608 | 177.20779 | 196.51396 |
| 8 | elvira | 13.22464 | 190.06911 | 198.55544 | 202.32002 | 169.33186 |
| 16 | youngs | 4.06200 | 54.84906 | 27.93468 | 78.03652 | 58.57597 |
| 16 | elvira | 4.09524 | 58.85969 | 36.57311 | 80.98227 | 59.02369 |

[rt0_capillary_resolved_face_elvira_history_8](artifacts/leg_hysing/rt0_capillary_resolved_face_elvira_history_8.json) · [rt0_resolved_face_elvira_external_errors_8](artifacts/leg_hysing/rt0_resolved_face_elvira_external_errors_8.json) · [rt0_capillary_resolved_face_elvira_history_16](artifacts/leg_hysing/rt0_capillary_resolved_face_elvira_history_16.json) · [rt0_resolved_face_elvira_external_errors_16](artifacts/leg_hysing/rt0_resolved_face_elvira_external_errors_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --check-against "$d/rt0_capillary_resolved_face_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_history_8.json" --check-against "$d/rt0_resolved_face_external_errors_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/rt0_capillary_resolved_face_elvira_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_elvira_history_8.json" --check-against "$d/rt0_resolved_face_elvira_external_errors_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --check-against "$d/rt0_capillary_resolved_face_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_history_16.json" --check-against "$d/rt0_resolved_face_external_errors_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --check-against "$d/rt0_capillary_resolved_face_elvira_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_elvira_history_16.json" --check-against "$d/rt0_resolved_face_elvira_external_errors_16.json"
```
