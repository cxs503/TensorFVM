# Restricting curvature donors to successful circular fits

A monotone three-column height stencil can reject a circular fit and fall back to a finite difference. The optional height_circular_fitted_extension transfers a neighbouring curvature only if every positively weighted graph orientation passed the arc fit. The receiver still needs aligned normals on a shared face. All other cells retain the original local estimate.

Use [offset ellipses with independent arc-integrated curvature](HYSING-ELLIPSE-ARC-EXTENSION.md). Relative L1 is the total arc-length-weighted absolute error divided by 2π. Use each cell’s actual fit decision, including the discriminant, Jacobian and final residual checks.

| Cells/side | Axis ratio | Angle (°) | Unrestricted / restricted receivers | Unrestricted L1 (%) | Restricted L1 (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 / 3 | 4.34471e-06 | 4.34471e-06 |
| 32 | 2 | 0 | 6 / 4 | 4.61042 | 5.3097 |
| 32 | 2 | 31 | 4 / 4 | 6.89601 | 6.90295 |
| 32 | 4 | 0 | 7 / 4 | 60.0551 | 23.6271 |
| 32 | 4 | 31 | 8 / 8 | 20.4607 | 20.4607 |
| 64 | 1 | 0 | 2 / 2 | 2.15306e-08 | 2.15306e-08 |
| 64 | 2 | 0 | 1 / 1 | 1.8446 | 1.8446 |
| 64 | 2 | 31 | 4 / 4 | 1.26234 | 1.37153 |
| 64 | 4 | 0 | 8 / 4 | 32.74 | 13.1409 |
| 64 | 4 | 31 | 6 / 6 | 24.2266 | 24.2266 |
| 128 | 1 | 0 | 0 / 0 | 2.05175e-10 | 2.05175e-10 |
| 128 | 2 | 0 | 0 / 0 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 / 1 | 0.386867 | 0.386867 |
| 128 | 4 | 0 | 5 / 5 | 5.42593 | 5.42593 |
| 128 | 4 | 31 | 4 / 4 | 6.53655 | 7.2715 |

Keep the [SI Case 2 material pair and RT0 face work](HYSING-RT0-FACE-CURVATURE.md) fixed and repeat each 3 s trajectory from rest twice. Speed RMS integrates deviation from the TP2D, FreeLIFE and MooNMD mean over 0.01–3 s. Skirt difference averages the symmetric differences of the three contours clipped at 13/16 m.

| Cells/diameter | Original speed RMS (mm/s) | Restricted speed RMS (mm/s) | Original skirt (cm²) | Restricted skirt (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 16.30209 | 16.22458 | 177.53194 | 177.40168 |
| 16 | 4.08239 | 4.03367 | 59.45268 | 59.95931 |

[ellipse_fitted_arc_donors](artifacts/leg_hysing/ellipse_fitted_arc_donors.json) · [rt0_capillary_height_circular_fitted_extension_history_8](artifacts/leg_hysing/rt0_capillary_height_circular_fitted_extension_history_8.json) · [rt0_capillary_height_circular_fitted_extension_history_16](artifacts/leg_hysing/rt0_capillary_height_circular_fitted_extension_history_16.json) · [rt0_capillary_fitted_extension_errors](artifacts/leg_hysing/rt0_capillary_fitted_extension_errors.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py tests/test_hysing_rt0_formulations.py
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_ellipse_arc_extension.py --check-against "$d/ellipse_arc_extension.json"
python scripts/verify_hysing_ellipse_arc_extension.py --fitted-donors --check-against "$d/ellipse_fitted_arc_donors.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_fitted_extension --check-against "$d/rt0_capillary_height_circular_fitted_extension_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_fitted_extension --check-against "$d/rt0_capillary_height_circular_fitted_extension_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_height_circular_fitted_extension_history_8.json" "$d/rt0_capillary_height_circular_fitted_extension_history_16.json" --check-against "$d/rt0_capillary_fitted_extension_errors.json"
```
