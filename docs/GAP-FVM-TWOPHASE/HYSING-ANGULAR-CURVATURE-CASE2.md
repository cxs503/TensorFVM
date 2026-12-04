# Angular curvature transfer in coupled Hysing Case 2

Keep the [length-donor controls](HYSING-FACET-LENGTH-DONORS.md), Youngs transport and RT0 capillary work. Change only the curvature transfer rule. Compare 0.01–3 s rise speed with the mean of TP2D, FreeLIFE and MooNMD; compare the final skirt below 0.8125 m by the mean symmetric area difference with the three outlines. Separately advance SI and rescaled canonical-material cases from rest with independent clocks to 3 s and compare recovered SI fields. Use reference length 0.5 m, speed 0.7 m/s, density 1000 kg/m³ and pressure 490 Pa. Exact unit covariance predicts zero difference. All new simulations were repeated independently.

| Cells/diameter | Weight | Speed RMS (mm/s) | Skirt difference (cm²) | Pressure conversion difference (Pa) |
|---:|---|---:|---:|---:|
| 8 | Length | 16.40677 | 176.98862 | 1.215164e-06 |
| 8 | Length and angle | 16.34320 | 177.25423 | 1.500638e-07 |
| 16 | Length | 4.05734 | 55.75027 | 1.540409e-06 |
| 16 | Length and angle | 4.13311 | 57.84684 | 0.2800159 |

[Speed and skirt errors](artifacts/leg_hysing/angular_curvature_case2_scores.json) · [Clock, velocity and gauge diagnostics](artifacts/leg_hysing/angular_curvature_case2_units.json) · [Exact ellipse operator checks](HYSING-ANGULAR-FACET-DONORS.md)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 8 --face-curvature height_circular_angular_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_history_8.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_angular_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_units.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 16 --face-curvature height_circular_angular_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_history_16.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_angular_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_units.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/angular_curvature_case2_scores.json
```
