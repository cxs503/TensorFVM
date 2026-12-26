# Local volume fitting for Case 2 with resolved curvature donors at 32 cells per diameter

Change only the normal used for geometric phase transport in the full-tank RT0 capillary calculation. Use the same resolved height-function curvature donors. Compare Youngs with the ELVIRA candidate-plane method and the locally optimized LVIRA fit. Reuse the verified Youngs and ELVIRA histories and repeat the new LVIRA trajectory from rest to 3 s. Measure rise-speed RMS against the three-group mean from 0.01 s, final skirt symmetric area difference below 0.8125 m against all three outlines, and signed terminal height error against each group. Subtract the corresponding [24-cell error](HYSING-CASE2-RESOLVED-LVIRA-24.md) from each 32-cell value to test whether the change with refinement has the same sign across methods.

| Transport normal | Rise speed RMS (mm/s) | Skirt difference (cm²) | TP2D height error (mm) | FreeLIFE height error (mm) | MooNMD height error (mm) |
|---|---:|---:|---:|---:|---:|
| youngs | 2.30681 | 38.16487 | 1.54369 | 14.65003 | 1.87407 |
| elvira | 2.37634 | 36.45990 | 2.27437 | 15.38071 | 2.60475 |
| lvira | 2.37353 | 37.72029 | 2.20149 | 15.30783 | 2.53187 |

| Transport normal | Change in speed RMS (mm/s) | Change in skirt error (cm²) |
|---|---:|---:|
| youngs | +0.13803 | -18.82232 |
| elvira | -0.02206 | -14.54496 |
| lvira | +0.03606 | -8.62777 |

[Full LVIRA trajectory](artifacts/leg_hysing/case2_resolved_lvira_history_32.json) · [Independent scores](artifacts/leg_hysing/case2_resolved_lvira_score_32.json) · [Three-method results](artifacts/leg_hysing/case2_resolved_transport_comparison_32.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 32 --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_score_32.json
```
