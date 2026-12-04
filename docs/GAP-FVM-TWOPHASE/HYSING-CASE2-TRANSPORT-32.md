# Case 2 transport normals at 32 cells per diameter

Use the [24-cell configuration and independent reference curves](HYSING-CASE2-TRANSPORT-24.md). Release a 0.5 m gas disc from rest in a 1 × 2 m tank. Liquid/gas densities are 1000/1 kg/m³ and dynamic viscosities are 10/0.1 Pa·s. Use gravity 0.98 m/s² and surface tension 1.96 N/m. Repeat each 3 s run independently and compare the archived histories byte for byte. Hold pressure, curvature and materials fixed. Integrate speed error over 0.01–3 s; compare gas below 13/16 m to each terminal reference contour. The mean area difference includes an unavoidable three-reference disagreement, an additional constraint from the simulated total skirt area, and the remaining excess at that fixed area.

| Cells/diameter | Transport normal | Speed RMS (mm/s) | Mean skirt difference (cm²) | Extra from total area (cm²) | Excess at fixed area (cm²) |
|---:|---|---:|---:|---:|---:|
| 24 | youngs | 2.16879 | 56.98719 | 5.39587 | 23.72974 |
| 32 | youngs | 2.30681 | 38.16487 | 1.99323 | 8.31006 |
| 24 | elvira | 2.39840 | 51.00486 | 5.01011 | 18.13317 |
| 32 | elvira | 2.37634 | 36.45990 | 2.18846 | 6.40985 |

[case2_transport_youngs_history_32](artifacts/leg_hysing/case2_transport_youngs_history_32.json) · [case2_transport_youngs_score_32](artifacts/leg_hysing/case2_transport_youngs_score_32.json) · [case2_transport_elvira_history_32](artifacts/leg_hysing/case2_transport_elvira_history_32.json) · [case2_transport_elvira_score_32](artifacts/leg_hysing/case2_transport_elvira_score_32.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction youngs --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_youngs_score_32.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_transport_elvira_score_32.json
```
