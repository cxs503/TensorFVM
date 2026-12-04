# Terminal Case 1 perimeter on the simulated fields

Use the [SI Case 1 bubble](HYSING-CASE1-RESOLVED-FACE.md) and [geometric perimeter controls](HYSING-PLIC-PERIMETER.md). Each simulation was run twice to 3 s. Removing the recorded terminal field reproduces the entire previously archived centre-observed trajectory. Reconstruct ELVIRA planes on each terminal field with the listed bulk-cell tolerances. Compare the union perimeter to each original published polygon and its geometrically classified raster reconstructed at zero tolerance. Both references are fixed while the solver-field tolerance changes. Internal face mismatch contributes to this particular perimeter measurement.

| Cells/diameter | Tolerance | In-cell lengths (mm) | Internal seams (mm) | Excess over TP2D (mm) | Excess over rasterized TP2D (mm) |
|---:|---:|---:|---:|---:|---:|
| 8 | 0e+00 | 23427.74141 | 20226.43410 | +41948.00480 | +41896.72631 |
| 8 | 1e-14 | 2052.74119 | 601.43383 | +948.00432 | +896.72582 |
| 8 | 1e-12 | 2052.74119 | 601.43383 | +948.00432 | +896.72582 |
| 16 | 0e+00 | 52617.60555 | 48981.86259 | +99893.29744 | +99851.35886 |
| 16 | 1e-14 | 1742.60537 | 75.61237 | +112.04704 | +70.10847 |
| 16 | 1e-12 | 1742.60537 | 75.61237 | +112.04704 | +70.10847 |
| 24 | 0e+00 | 82075.12946 | 78465.00906 | +158833.96781 | +158823.30729 |
| 24 | 1e-14 | 1741.79594 | 69.17549 | +104.80073 | +94.14021 |
| 24 | 1e-12 | 1720.96261 | 48.34216 | +63.13406 | +52.47355 |

[case1_terminal_perimeter_field_8](artifacts/leg_hysing/case1_terminal_perimeter_field_8.json) · [case1_terminal_perimeter_field_16](artifacts/leg_hysing/case1_terminal_perimeter_field_16.json) · [case1_terminal_perimeter_field_24](artifacts/leg_hysing/case1_terminal_perimeter_field_24.json) · [case1_terminal_perimeter_errors](artifacts/leg_hysing/case1_terminal_perimeter_errors.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_16.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_24.json
python scripts/compare_hysing_measured_perimeter.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_plic_perimeter_control.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_field_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_terminal_perimeter_errors.json
```
