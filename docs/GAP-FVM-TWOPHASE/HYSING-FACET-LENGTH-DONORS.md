# Weighting donor curvature by reconstructed PLIC length

The optional height_circular_length_extension averages neighbouring graph curvatures with positive reconstructed interface length as the weight. The control uses liquid fraction times gas fraction. Both require a resolved facet at source and receiver. The receiver still needs aligned normals on a shared face. All other cells retain the original local estimate.

Use [offset ellipses with independent arc-integrated curvature](HYSING-ELLIPSE-ARC-EXTENSION.md). Relative L1 is the total arc-length-weighted absolute error divided by 2π. Each pair of experiments uses the same geometrical receiver criterion.

| Cells/side | Axis ratio | Angle (°) | Fraction / length receivers | Fraction L1 (%) | Length L1 (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 / 3 | 4.34471e-06 | 4.34521e-06 |
| 32 | 2 | 0 | 6 / 6 | 4.61042 | 4.89855 |
| 32 | 2 | 31 | 4 / 4 | 6.89601 | 6.76535 |
| 32 | 4 | 0 | 7 / 7 | 60.0551 | 60.0551 |
| 32 | 4 | 31 | 8 / 8 | 20.4607 | 20.3927 |
| 64 | 1 | 0 | 2 / 2 | 2.15306e-08 | 2.15305e-08 |
| 64 | 2 | 0 | 1 / 1 | 1.8446 | 1.84466 |
| 64 | 2 | 31 | 4 / 4 | 1.26234 | 1.15977 |
| 64 | 4 | 0 | 8 / 8 | 32.74 | 29.701 |
| 64 | 4 | 31 | 6 / 6 | 24.2266 | 24.2265 |
| 128 | 1 | 0 | 0 / 0 | 2.05175e-10 | 2.05175e-10 |
| 128 | 2 | 0 | 0 / 0 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 / 1 | 0.386867 | 0.386889 |
| 128 | 4 | 0 | 5 / 5 | 5.42593 | 5.51308 |
| 128 | 4 | 31 | 4 / 4 | 6.53655 | 5.98482 |

Keep the [SI Case 2 material pair and RT0 face work](HYSING-RT0-FACE-CURVATURE.md) fixed and repeat each 3 s trajectory from rest twice. Speed RMS integrates deviation from the TP2D, FreeLIFE and MooNMD mean over 0.01–3 s. Skirt difference averages the symmetric differences of the three contours clipped at 13/16 m.

| Cells/diameter | Original speed RMS (mm/s) | Length-weighted speed RMS (mm/s) | Original skirt (cm²) | Length-weighted skirt (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 16.40749 | 16.40677 | 176.93261 | 176.98862 |
| 16 | 4.06200 | 4.05734 | 54.84906 | 55.75027 |

[ellipse_resolved_arc_donors](artifacts/leg_hysing/ellipse_resolved_arc_donors.json) · [ellipse_length_weighted_arc_donors](artifacts/leg_hysing/ellipse_length_weighted_arc_donors.json) · [rt0_capillary_height_circular_length_extension_history_8](artifacts/leg_hysing/rt0_capillary_height_circular_length_extension_history_8.json) · [rt0_capillary_height_circular_length_extension_history_16](artifacts/leg_hysing/rt0_capillary_height_circular_length_extension_history_16.json) · [rt0_capillary_length_extension_errors](artifacts/leg_hysing/rt0_capillary_length_extension_errors.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py tests/test_hysing_rt0_formulations.py
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_ellipse_arc_extension.py --resolved-donors --check-against "$d/ellipse_resolved_arc_donors.json"
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --check-against "$d/ellipse_length_weighted_arc_donors.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_length_extension --check-against "$d/rt0_capillary_height_circular_length_extension_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_length_extension --check-against "$d/rt0_capillary_height_circular_length_extension_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_height_circular_length_extension_history_8.json" "$d/rt0_capillary_height_circular_length_extension_history_16.json" --check-against "$d/rt0_capillary_length_extension_errors.json"
```
