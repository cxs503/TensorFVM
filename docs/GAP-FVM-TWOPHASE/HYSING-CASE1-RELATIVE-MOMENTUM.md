# Local relative material momentum in Hysing Case 1

Use the [Case 1 tank, materials and SI units](HYSING-CASE1-RESOLVED-FACE.md). Accumulate transported momentum relative to the local velocity instead of recovering a velocity increment by subtracting the original velocity after transport, keeping the resolved-face circular curvature rule, RT0 projection and baseline adaptive stepping. Each simulation starts from rest and ends at 3 s. Compare speed and centre height with the mean of three independent trajectories using a time-weighted RMS over 0.01–3 s. The last three columns give the area of the symmetric difference with each published terminal contour. Each relative-momentum run was repeated from rest. Both repetitions gave identical archived histories.

| Cells/diameter | Momentum | Speed (mm/s) | Centre (mm) | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | absolute | 6.44731 | 1.82797 | 195.7093 | 197.6360 | 197.0623 |
| 8 | relative | 6.44731 | 1.82797 | 195.7093 | 197.6360 | 197.0624 |
| 16 | absolute | 1.23978 | 2.32472 | 71.9689 | 87.6490 | 67.7672 |
| 16 | relative | 1.23978 | 2.32472 | 71.9688 | 87.6490 | 67.7672 |

[case1_height_circular_resolved_extension_relative_history_8](artifacts/leg_hysing/case1_height_circular_resolved_extension_relative_history_8.json) · [case1_height_circular_resolved_extension_relative_history_16](artifacts/leg_hysing/case1_height_circular_resolved_extension_relative_history_16.json) · [case1_relative_momentum_external](artifacts/leg_hysing/case1_relative_momentum_external.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --relative-momentum --check-against "$d/case1_height_circular_resolved_extension_relative_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/case1_height_circular_resolved_extension_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --relative-momentum --check-against "$d/case1_height_circular_resolved_extension_relative_history_16.json"
jq -s . "$d/case1_height_circular_resolved_extension_history_8.json" "$d/case1_height_circular_resolved_extension_relative_history_8.json" "$d/case1_height_circular_resolved_extension_history_16.json" "$d/case1_height_circular_resolved_extension_relative_history_16.json" > /tmp/case1-momentum-histories.json
python scripts/verify_hysing_trajectory_spread.py "$ref" /tmp/case1-momentum-histories.json --check-against "$d/case1_relative_momentum_external.json"
```
