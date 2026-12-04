# RT0 capillary face work with circular curvature at 24 cells per bubble diameter

Select the nonextended circular fit on the [16-cell evidence](HYSING-RT0-FACE-CURVATURE.md). It reduced both rise-speed RMS and mean skirt difference there. Freeze this choice before the 24-cell comparison. Use the same Case 2 (D = 0.5 m, tank 1 × 2 m, liquid/gas density 1000/1 kg/m³, viscosity 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m). Use the original SI material momentum, explicit viscous stress, parent RT0 pressure mesh and arithmetic face force. Repeat the new trajectory twice from rest.

Integrate speed RMS about the TP2D, FreeLIFE and MooNMD mean over 0.01–3 s. Clip each final reference at y = 13/16 m and report its covered fraction. The equal-group mean symmetric difference counts both missing and extra gas.

| Cells/diameter | Curvature | Speed RMS (mm/s) | Skirt difference (cm²) | TP2D / FreeLIFE / MooNMD recall (%) |
|---:|---|---:|---:|---|
| 16 | height_parabola | 4.1989 | 48.6852 | 78.51 / 19.28 / 0.00 |
| 16 | height_circular | 4.1749 | 46.9147 | 82.58 / 22.67 / 0.00 |
| 24 | height_parabola | 2.3326 | 59.2517 | 1.23 / 1.12 / 20.50 |
| 24 | height_circular | 2.2972 | 61.7685 | 3.16 / 4.89 / 3.97 |

[Raw trajectory](artifacts/leg_hysing/rt0_capillary_height_circular_history_24.json) · [Independent scores](artifacts/leg_hysing/rt0_capillary_circular_16_24_comparison.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_capillary --face-curvature height_parabola --check-against "$d/rt0_capillary_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_capillary --face-curvature height_circular --check-against "$d/rt0_capillary_height_circular_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_capillary --face-curvature height_parabola --check-against "$d/rt0_capillary_history_24.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_capillary --face-curvature height_circular --check-against "$d/rt0_capillary_height_circular_history_24.json"
python scripts/compare_hysing_capillary_curvatures.py "$ref" "$d" --cells 16 24 --curvatures height_parabola height_circular --check-against "$d/rt0_capillary_circular_16_24_comparison.json"
```
