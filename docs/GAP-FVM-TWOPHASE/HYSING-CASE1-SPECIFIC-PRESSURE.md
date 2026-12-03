# Matched pressure geometry on Hysing Case 1

Case 1 releases a 0.5 m bubble in a 1 × 2 m tank from rest. Set liquid/gas densities to 1000/100 kg/m³, viscosities to 10/1 Pa·s, gravity to 0.98 m/s² and surface tension to 24.5 N/m. The horizontal walls are no-slip and the side walls free-slip. Hold Youngs phase transport, relative material momentum and the implicit viscous stress fixed. Compare ELVIRA pressure geometry with Youngs pressure geometry matched to transport. Repeat each full-tank trajectory twice, retaining the accepted clocks, physical observations and reference hashes. Each pair reproduced the archived history byte for byte.

Interpolate each of TP2D, FreeLIFE and MooNMD at the union of their native time knots and the solver's accepted times. Integrate the square of the piecewise-linear difference from their mean over 0.01–3 s. At 3 s compare the full gas region with each reference polygon separately using the symmetric difference in area. The independent groups' speed RMS spread about their mean is 0.21662 mm/s.

| Cells/diameter | Model | Steps | Speed RMS (mm/s) | Centre height RMS (mm) | Whole-bubble area difference TP2D / FreeLIFE / MooNMD (cm²) |
|---:|---|---:|---:|---:|---|
| 8 | rt0_specific_clock | 151 | 4.1607 | 3.9842 | 185.414 / 198.611 / 185.019 |
| 8 | rt0_matched_specific_clock | 151 | 4.0508 | 4.0849 | 179.353 / 192.691 / 178.746 |
| 16 | rt0_specific_clock | 427 | 2.0426 | 3.2813 | 108.470 / 124.199 / 104.257 |
| 16 | rt0_matched_specific_clock | 427 | 2.0404 | 3.2811 | 108.459 / 124.186 / 104.247 |

[case1_rt0_specific_clock_history_8](artifacts/leg_hysing/case1_rt0_specific_clock_history_8.json) · [case1_rt0_matched_specific_clock_history_8](artifacts/leg_hysing/case1_rt0_matched_specific_clock_history_8.json) · [case1_rt0_specific_clock_history_16](artifacts/leg_hysing/case1_rt0_specific_clock_history_16.json) · [case1_rt0_matched_specific_clock_history_16](artifacts/leg_hysing/case1_rt0_matched_specific_clock_history_16.json) · [case1_specific_pressure_comparison](artifacts/leg_hysing/case1_specific_pressure_comparison.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_rt0_specific_clock_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_matched_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_rt0_matched_specific_clock_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_rt0_specific_clock_history_16.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_matched_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_rt0_matched_specific_clock_history_16.json
python scripts/compare_hysing_case1_specific_pressure.py "$ref" "$archive" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_specific_pressure_comparison.json
```
