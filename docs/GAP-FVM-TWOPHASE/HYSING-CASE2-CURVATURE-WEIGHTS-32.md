# Two curvature weights in the 32-cell Hysing Case 2 tank

Continue the [24-cell curvature benchmark](HYSING-CASE2-CURVATURE-SKIRT-24.md) and [three-grid unit audit](HYSING-CASE2-UNITS-24.md). Use 32 cells per diameter, Youngs transport and RT0 capillary work to 3 s. Compare rise speed to the mean of TP2D, FreeLIFE and MooNMD and skirt symmetric-difference area below 0.8125 m separately against their terminal outlines. Independently compare canonical-material runs in SI and units of 0.5 m, 0.7 m/s and 1000 kg/m³. Exact unit covariance predicts zero restored field difference. The pressure unit is 490 Pa. The pressure residual after removing the mean measures disagreement in spatial variation. Every new run reproduced from rest.

| Curvature weighting | Speed RMS (mm/s) | Skirt error (cm²) | Raw pressure difference (Pa) | Centered pressure difference (Pa) |
|---|---:|---:|---:|---:|
| Mixed fraction | 2.306811 | 38.164873 | 257.887 | 257.887 |
| Facet length | 2.313266 | 37.617639 | 126.181 | 126.181 |

[Full terminal field and trajectory](artifacts/leg_hysing/case2_curvature_length_history_32.json) · [Three-group errors](artifacts/leg_hysing/case2_curvature_length_score_32.json) · [Pressure, velocity, phase and clock comparisons](artifacts/leg_hysing/case2_curvature_weight_units_32.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_length_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_score_32.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 32 --duration 3 --model rt0_capillary --length-unit .5 --velocity-unit .7 --density-unit 1000 --canonical-material-units --pressure-gauge --face-curvature height_circular_resolved_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_weight_units_32.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 32 --duration 3 --model rt0_capillary --length-unit .5 --velocity-unit .7 --density-unit 1000 --canonical-material-units --pressure-gauge --face-curvature height_circular_length_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_weight_units_32.json
```
