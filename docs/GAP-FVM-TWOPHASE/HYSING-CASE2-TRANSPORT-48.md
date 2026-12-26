# Case 2 transport normals at 48 cells per diameter

Use the [32-cell configuration and independent reference curves](HYSING-CASE2-TRANSPORT-32.md). Release a 0.5 m gas disc from rest in a 1 × 2 m tank. Liquid/gas densities are 1000/1 kg/m³ and dynamic viscosities are 10/0.1 Pa·s. Use gravity 0.98 m/s² and surface tension 1.96 N/m. Repeat each 3 s run independently and compare the archived histories byte for byte. Hold pressure, curvature and materials fixed. Integrate speed error over 0.01–3 s; compare gas below 13/16 m to each terminal reference contour. The mean area difference includes an unavoidable three-reference disagreement, an additional constraint from the simulated total skirt area, and the remaining excess at that fixed area.

| Cells/diameter | Transport normal | Speed RMS (mm/s) | Mean skirt difference (cm²) | Extra from total area (cm²) | Excess at fixed area (cm²) |
|---:|---|---:|---:|---:|---:|
| 32 | youngs | 2.30681 | 38.16487 | 1.99323 | 8.31006 |
| 48 | youngs | 2.53746 | 33.26455 | 3.68763 | 1.71534 |
| 32 | elvira | 2.37634 | 36.45990 | 2.18846 | 6.40985 |
| 48 | elvira | 2.47104 | 33.79556 | 3.53532 | 2.39865 |

[case2_transport_youngs_history_48](artifacts/leg_hysing/case2_transport_youngs_history_48.json) · [case2_transport_youngs_score_48](artifacts/leg_hysing/case2_transport_youngs_score_48.json) · [case2_transport_elvira_history_48](artifacts/leg_hysing/case2_transport_elvira_history_48.json) · [case2_transport_elvira_score_48](artifacts/leg_hysing/case2_transport_elvira_score_48.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_history_48.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_history_48.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_score_48.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 48 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_history_48.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_history_48.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_score_48.json
```
