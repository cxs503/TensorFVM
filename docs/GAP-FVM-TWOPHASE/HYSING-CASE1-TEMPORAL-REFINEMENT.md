# Time-step sensitivity of the resolved curvature extension in Case 1

Use the SI [Case 1 material pair, initial conditions and RT0 configuration](HYSING-CASE1-RESOLVED-FACE.md). Hold the transport grid fixed and multiply each candidate stable time step by the listed factor over the complete rise to 3 s. Rerun from rest for each factor. Trajectories are piecewise linear on their own accepted clocks. Integrate the squared differences exactly over the union of knots from 0.01 to 3 s, comparing against the three-group mean and against the preceding larger step factor. Area is the symmetric difference of the final bubble outline against each group in the order TP2D, FreeLIFE and MooNMD. The last two trajectory columns measure sensitivity to the step size on a fixed spatial grid.

| Cells/diameter | Factor | Steps | External speed RMS (mm/s) | External centre RMS (mm) | Successive speed RMS (mm/s) | Successive centre RMS (mm) | Outline errors (cm²) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 8 | 1.0 | 151 | 6.44731 | 1.82797 | — | — | 195.70928 / 197.63597 / 197.06234 |
| 8 | 0.5 | 302 | 7.58929 | 2.34988 | 2.49517 | 0.730777 | 163.70142 / 164.97424 / 165.73057 |
| 8 | 0.25 | 603 | 8.1078 | 2.78318 | 1.07221 | 0.500096 | 163.31575 / 161.19352 / 165.84012 |
| 16 | 1.0 | 427 | 1.23978 | 2.32472 | — | — | 71.96885 / 87.64899 / 67.76719 |
| 16 | 0.5 | 853 | 0.937265 | 2.09786 | 0.673137 | 0.374788 | 62.59128 / 77.10640 / 59.09323 |
| 16 | 0.25 | 1705 | 0.945552 | 1.99348 | 0.363959 | 0.195438 | 59.86258 / 71.29695 / 56.74724 |

[case1_height_circular_resolved_extension_half_history_8](artifacts/leg_hysing/case1_height_circular_resolved_extension_half_history_8.json) · [case1_height_circular_resolved_extension_quarter_history_8](artifacts/leg_hysing/case1_height_circular_resolved_extension_quarter_history_8.json) · [case1_height_circular_resolved_extension_half_history_16](artifacts/leg_hysing/case1_height_circular_resolved_extension_half_history_16.json) · [case1_height_circular_resolved_extension_quarter_history_16](artifacts/leg_hysing/case1_height_circular_resolved_extension_quarter_history_16.json) · [case1_resolved_temporal_refinement](artifacts/leg_hysing/case1_resolved_temporal_refinement.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --time-refinement 0 3 0.5 --check-against "$d/case1_height_circular_resolved_extension_half_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --time-refinement 0 3 0.25 --check-against "$d/case1_height_circular_resolved_extension_quarter_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --time-refinement 0 3 0.5 --check-against "$d/case1_height_circular_resolved_extension_half_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --time-refinement 0 3 0.25 --check-against "$d/case1_height_circular_resolved_extension_quarter_history_16.json"
python scripts/compare_hysing_case1_time_refinement.py "$ref" "$d" --check-against "$d/case1_resolved_temporal_refinement.json"
```
