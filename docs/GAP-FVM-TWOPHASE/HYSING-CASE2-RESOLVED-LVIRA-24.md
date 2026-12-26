# Local volume fitting for Case 2 with resolved curvature donors at 24 cells per diameter

Change only the normal used for geometric phase transport in the full-tank RT0 capillary calculation. Use the same resolved height-function curvature donors. Compare Youngs with the ELVIRA candidate-plane method and the locally optimized LVIRA fit. Reuse the verified Youngs and ELVIRA histories and repeat the new LVIRA trajectory from rest to 3 s. Measure rise-speed RMS against the three-group mean from 0.01 s, final skirt symmetric area difference below 0.8125 m against all three outlines, and signed terminal height error against each group.

| Transport normal | Rise speed RMS (mm/s) | Skirt difference (cm²) | TP2D height error (mm) | FreeLIFE height error (mm) | MooNMD height error (mm) |
|---|---:|---:|---:|---:|---:|
| youngs | 2.16879 | 56.98719 | 2.35070 | 15.45704 | 2.68108 |
| elvira | 2.39840 | 51.00486 | 2.37918 | 15.48552 | 2.70956 |
| lvira | 2.33747 | 46.34805 | 2.61438 | 15.72072 | 2.94476 |

[Full LVIRA trajectory](artifacts/leg_hysing/case2_resolved_lvira_history_24.json) · [Independent scores](artifacts/leg_hysing/case2_resolved_lvira_score_24.json) · [Three-method results](artifacts/leg_hysing/case2_resolved_transport_comparison_24.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --model rt0_capillary --cells 24 --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_history_24.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_lvira_score_24.json
```
