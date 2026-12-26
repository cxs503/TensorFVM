# Extending the Case 2 curvature-weight comparison to 24 cells per diameter

Keep the [SI benchmark, RT0 pressure projection and curvature reconstruction](HYSING-FACET-LENGTH-DONORS.md) fixed. Repeat both 24-cell simulations from rest to 3 s, retaining the complete liquid fraction field. Compare speed over 0.01–3 s against the mean of the TP2D, FreeLIFE and MooNMD curves. Average the three symmetric area differences of the terminal gas skirt below 13/16 m. The consensus score files include the dispersion between the external references.

| Donor weight | Cells/diameter | Speed RMS (mm/s) | Mean skirt error (cm²) |
|---|---:|---:|---:|
| resolved | 16 | 4.06200 | 54.84906 |
| resolved | 24 | 2.16879 | 56.98719 |
| length | 16 | 4.05734 | 55.75027 |
| length | 24 | 2.25477 | 59.23241 |

[case2_curvature_resolved_history_24](artifacts/leg_hysing/case2_curvature_resolved_history_24.json) · [case2_curvature_resolved_score_24](artifacts/leg_hysing/case2_curvature_resolved_score_24.json) · [case2_curvature_length_history_24](artifacts/leg_hysing/case2_curvature_length_history_24.json) · [case2_curvature_length_score_24](artifacts/leg_hysing/case2_curvature_length_score_24.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --include-terminal-field --check-against "$d/case2_curvature_resolved_history_24.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_curvature_resolved_history_24.json" --check-against "$d/case2_curvature_resolved_score_24.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 24 --model rt0_capillary --face-curvature height_circular_length_extension --include-terminal-field --check-against "$d/case2_curvature_length_history_24.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_curvature_length_history_24.json" --check-against "$d/case2_curvature_length_score_24.json"
```
