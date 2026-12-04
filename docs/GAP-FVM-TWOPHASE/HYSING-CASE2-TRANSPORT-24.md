# Comparing transport normals on the 24-cell Case 2 mesh

Hold [Case 2 materials, curvature, and capillary pressure work](HYSING-CASE2-RESOLVED-TRANSPORT.md) fixed. Compare Youngs and ELVIRA normals for the transported volume fractions; retain each full terminal field. The velocity metric is the time-weighted RMS deviation from the three-group mean over 0.01–3 s. The terminal skirt metric is the symmetric area difference below 13/16 m. The three published outlines differ, so check the individual values as well as their mean.

| Cells/diameter | Transport | Speed RMS (mm/s) | Mean skirt (cm²) | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|
| 16 | youngs | 4.06200 | 54.84906 | 27.93468 | 78.03652 | 58.57597 |
| 16 | elvira | 4.09524 | 58.85969 | 36.57311 | 80.98227 | 59.02369 |
| 24 | youngs | 2.16879 | 56.98719 | 46.32452 | 76.80286 | 47.83419 |
| 24 | elvira | 2.39840 | 51.00486 | 36.05977 | 68.77525 | 48.17956 |

[24-cell ELVIRA history and terminal field](artifacts/leg_hysing/case2_resolved_elvira_history_24.json) · [Consensus scores](artifacts/leg_hysing/case2_resolved_elvira_score_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_elvira_history_24.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_elvira_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_elvira_score_24.json
```
