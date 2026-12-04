# Weighted-frame curvature in coupled Hysing Case 2

Keep the resolved-donor controls, Youngs transport and RT0 capillary work. Cross two donor weights with two fallback coordinate frames. Compare 0.01–3 s rise speed with the mean of TP2D, FreeLIFE and MooNMD; compare the final skirt below 0.8125 m by the mean symmetric area difference with the three outlines. Separately advance SI and rescaled canonical-material cases from rest with independent clocks to 3 s and compare recovered SI fields. Use reference length 0.5 m, speed 0.7 m/s, density 1000 kg/m³ and pressure 490 Pa. Exact unit covariance predicts zero difference. All new simulations were repeated independently.

| Cells/diameter | Weight | Speed RMS (mm/s) | Skirt difference (cm²) | Pressure conversion difference (Pa) |
|---:|---|---:|---:|---:|
| 8 | Fraction / nearest | 16.40749 | 176.93261 | 2.079603e-06 |
| 8 | Length / nearest | 16.40677 | 176.98862 | 1.215164e-06 |
| 8 | Fraction / weighted | 17.01934 | 171.11353 | 6.615087e-08 |
| 8 | Length / weighted | 17.01638 | 171.10308 | 1.558702e-07 |
| 16 | Fraction / nearest | 4.06200 | 54.84906 | 0.0001071213 |
| 16 | Length / nearest | 4.05734 | 55.75027 | 1.540409e-06 |
| 16 | Fraction / weighted | 3.92136 | 62.91538 | 4.557418e-05 |
| 16 | Length / weighted | 3.92497 | 62.95257 | 1.259231e-05 |

[Speed and skirt errors](artifacts/leg_hysing/length_frame_case2_scores.json) · [Clock, velocity and gauge diagnostics](artifacts/leg_hysing/length_frame_case2_units.json) · [Exact ellipse operator checks](HYSING-LENGTH-WEIGHTED-FRAME.md)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 8 --face-curvature height_circular_length_weighted_frame_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_history_8.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_length_weighted_frame_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_units.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 16 --face-curvature height_circular_length_weighted_frame_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_history_16.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_length_weighted_frame_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_units.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/length_frame_case2_scores.json
```
