# Circularity on three Case 1 grids with matched contour observations

Use the [ELVIRA finite-volume cases](HYSING-CASE1-SUBCELL-THREE-GRIDS.md) and the published TP2D, FreeLIFE and MooNMD histories. Apply the ordinary smoothed half-fraction contour and the raw half-fraction contour to each identical accepted field. Both use the equal-area circle perimeter as numerator. Check the raw contour is closed and its measured length reproduces its circularity. The observed minimum uses the complete 0–3 s trajectory; the RMS against each published curve uses 0.01–3 s with piecewise-linear integration. At 3 s, also rasterize each published polygon on the same mesh and apply the same observer to the external field. The last column subtracts this matched reference from the solver. All existing observations, times and terminal overlaps are identical to the archived production histories.

| Cells/diameter | Observer | Minimum | Minimum time (s) | TP2D history RMS | Terminal difference against matched TP2D polygon |
|---:|---|---:|---:|---:|---:|
| 8 | production | 0.942418 | 2.13059 | 0.041565 | +0.014063 |
| 8 | raw | 0.866713 | 2.13059 | 0.015734 | +0.018085 |
| 16 | production | 0.912265 | 1.82336 | 0.010715 | -0.000549 |
| 16 | raw | 0.897193 | 1.80224 | 0.002310 | -0.000909 |
| 24 | production | 0.906931 | 1.91500 | 0.004635 | -0.000817 |
| 24 | raw | 0.899526 | 1.89216 | 0.001975 | -0.002281 |

[case1_elvira_raw_contour_history_8](artifacts/leg_hysing/case1_elvira_raw_contour_history_8.json) · [case1_elvira_raw_contour_history_16](artifacts/leg_hysing/case1_elvira_raw_contour_history_16.json) · [case1_elvira_raw_contour_history_24](artifacts/leg_hysing/case1_elvira_raw_contour_history_24.json) · [case1_elvira_contour_errors](artifacts/leg_hysing/case1_elvira_contour_errors.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --raw-contours --check-against "$d/case1_elvira_raw_contour_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --raw-contours --check-against "$d/case1_elvira_raw_contour_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --raw-contours --check-against "$d/case1_elvira_raw_contour_history_24.json"
jq -s . "$d"/case1_elvira_raw_contour_history_{8,16,24}.json >/tmp/case1-contour-inputs.json
python scripts/compare_hysing_contour_minima.py "$ref" /tmp/case1-contour-inputs.json --check-against "$d/case1_elvira_contour_errors.json"
```
