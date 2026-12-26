# Grid sensitivity of matched pressure and transport normals

Use Hysing Case 2 in a 1 × 2 m tank with a 0.5 m diameter bubble released from rest. The liquid/gas densities are 1000/1 kg/m³, viscosities 10/0.1 Pa s, surface tension 1.96 N/m and gravity 0.98 m/s². Keep relative material momentum, liquid-specific time stepping, implicit viscous stress and Youngs transport fixed. Compare ELVIRA pressure geometry with a pressure geometry sharing the transport normal. The [two-grid and installed-package check](HYSING-MATCHED-SPECIFIC-PRESSURE.md) supplies the prior rows. Two independent 24-cell matched runs reached 3 s and reproduced the full archived history byte for byte.

Measure speed RMS relative to the mean independent TP2D, FreeLIFE and MooNMD histories. At 3 s integrate the gas regions below 13/16 m for each of the three original polygons. Report their mean symmetric area difference and the fraction of each reference skirt covered.

| Cells/diameter | Formulation | Accepted steps | Speed RMS (mm/s) | Mean skirt error (cm²) | TP2D / FreeLIFE / MooNMD coverage (%) |
|---:|---|---:|---:|---:|---|
| 8 | rt0_specific_clock | 766 | 14.332 | 172.964 | 60.87 / 43.58 / 26.44 |
| 8 | rt0_matched_specific_clock | 766 | 14.696 | 171.425 | 75.93 / 41.56 / 17.16 |
| 16 | rt0_specific_clock | 2996 | 4.796 | 59.164 | 69.54 / 11.15 / 0.00 |
| 16 | rt0_matched_specific_clock | 2996 | 4.864 | 59.722 | 63.83 / 7.81 / 0.00 |
| 24 | rt0_specific_clock | 6698 | 3.511 | 55.456 | 0.00 / 3.94 / 0.00 |
| 24 | rt0_matched_specific_clock | 6697 | 3.422 | 53.123 | 0.00 / 8.05 / 7.95 |

At 24 cells per diameter the change in speed RMS is -0.089 mm/s and the change in mean skirt error is -2.333 cm². The individual overlap fractions show which reference shapes contribute to the aggregate.

[Complete history](artifacts/leg_hysing/rt0_matched_specific_clock_history_24.json) · [Grid comparison](artifacts/leg_hysing/rt0_matched_specific_three_grids.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_matched_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_clock_history_24.json
python scripts/compare_hysing_matched_specific.py "$ref" "$archive" --cells 8 16 24 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_three_grids.json
```
