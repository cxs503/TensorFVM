# Circular curvature in the RT0 capillary face-work formulation

The [earlier matched comparison](HYSING-24-SPEED-AND-COVERAGE.md) found that `rt0_capillary` recovered portions of the external skirt on the 16-cell grid. Start with that solver and change only its CSF curvature. Keep the face force interpolation arithmetic, ELVIRA pressure geometry, parent transport grid, material momentum and explicit viscous stress fixed. Use the SI Case 2 bubble with diameter 0.5 m, a 1 × 2 m tank, liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Integrate twice independently to 3 s.

Compare rise velocity with the mean of TP2D, FreeLIFE and MooNMD over 0.01–3 s. At 3 s, clip each original contour below 13/16 m. Divide the common area by each group’s skirt area to compute recall. The average symmetric difference counts both missed and spurious gas area, and complements recall.

| Cells/diameter | Curvature | Speed RMS (mm/s) | Mean skirt difference (cm²) | Recall TP2D / FreeLIFE / MooNMD (%) |
|---:|---|---:|---:|---|
| 8 | height_parabola | 16.33717 | 175.94480 | 96.60 / 50.24 / 6.70 |
| 8 | height_circular | 16.40457 | 176.65420 | 97.47 / 49.62 / 6.85 |
| 8 | height_circular_extended | 16.30209 | 177.53194 | 96.96 / 49.35 / 7.33 |
| 16 | height_parabola | 4.19895 | 48.68519 | 78.51 / 19.28 / 0.00 |
| 16 | height_circular | 4.17489 | 46.91474 | 82.58 / 22.67 / 0.00 |
| 16 | height_circular_extended | 4.08239 | 59.45268 | 56.22 / 3.94 / 0.00 |

## Independent clocks and physical units

At 8 cells per diameter, repeat the extended curvature calculation in SI and in units of 0.5 m, 0.25 m/s and each density shown. Advance with separate stable steps clipped to 3 s. Convert pressure by the density unit times the squared velocity unit. Compare the maximum absolute field differences at the common physical endpoint. The clock column reports the largest skew at equal step indices.

| Density unit (kg/m³) | SI / converted steps | Clock skew (s) | Fraction | Speed (m/s) | Pressure (Pa) |
|---:|---:|---:|---:|---:|---:|
| 1024 | 768 / 768 | 0 | 0 | 0 | 0 |
| 997 | 768 / 768 | 0.00112294 | 0.0256258 | 0.0138175 | 6.91897 |

[rt0_capillary_extended_curvature_startup](artifacts/leg_hysing/rt0_capillary_extended_curvature_startup.json) · [rt0_capillary_extended_curvature_units](artifacts/leg_hysing/rt0_capillary_extended_curvature_units.json) · [rt0_capillary_height_circular_history_8](artifacts/leg_hysing/rt0_capillary_height_circular_history_8.json) · [rt0_capillary_height_circular_extended_history_8](artifacts/leg_hysing/rt0_capillary_height_circular_extended_history_8.json) · [rt0_capillary_height_circular_history_16](artifacts/leg_hysing/rt0_capillary_height_circular_history_16.json) · [rt0_capillary_height_circular_extended_history_16](artifacts/leg_hysing/rt0_capillary_height_circular_extended_history_16.json) · [rt0_capillary_face_curvature_comparison](artifacts/leg_hysing/rt0_capillary_face_curvature_comparison.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_rt0_density_units.py
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --formulation rt0_capillary --face-curvature height_circular_extended >/tmp/rt0-curvature-cli.json
cmp /tmp/rt0-curvature-cli.json "$d/rt0_capillary_extended_curvature_startup.json"
python scripts/verify_rt0_independent_clocks.py --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_extended --length-unit .5 --velocity-unit .25 --density-unit 1024 --check-against "$d/rt0_capillary_extended_curvature_units.json"
python scripts/verify_rt0_independent_clocks.py --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_extended --length-unit .5 --velocity-unit .25 --density-unit 997 --check-against "$d/rt0_capillary_extended_curvature_units.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_parabola --check-against "$d/rt0_capillary_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular --check-against "$d/rt0_capillary_height_circular_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_extended --check-against "$d/rt0_capillary_height_circular_extended_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_parabola --check-against "$d/rt0_capillary_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular --check-against "$d/rt0_capillary_height_circular_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_extended --check-against "$d/rt0_capillary_height_circular_extended_history_16.json"
python scripts/compare_hysing_capillary_curvatures.py "$ref" "$d" --check-against "$d/rt0_capillary_face_curvature_comparison.json"
```
