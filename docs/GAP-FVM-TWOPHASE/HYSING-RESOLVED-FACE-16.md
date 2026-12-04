# Resolved-face transfer at 16 cells per diameter

Repeat the [8-cell case](HYSING-RESOLVED-FACE-DONORS.md) from rest at 16 cells per diameter with the original face-neighbour and the PLIC-facet criterion. Use the same canonical material assembly, explicit RT0 face work, interface tension and unrestricted independent stable steps. Native SI and conventional bubble units (0.5 m, 0.7 m/s, 1000 kg/m³) each reach 3 s. The fraction, velocity and pressure columns compare matching physical endpoints. The two rightmost columns compare SI speed with the TP2D, FreeLIFE and MooNMD mean over 0.01–3 s and report the mean three-group skirt symmetric difference at 3 s. Each new simulation was repeated independently.

| Cells/diameter | Rule | SI / converted steps | Fraction difference | Velocity difference (m/s) | Pressure difference (Pa) | External speed RMS (mm/s) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | original | 768 / 768 | 0.03497052 | 0.01383656 | 9.145035 | 16.302095 | 177.531938 |
| 8 | resolved | 767 / 767 | 3.002963e-08 | 2.065729e-08 | 2.079603e-06 | 16.407492 | 176.932611 |
| 16 | original | 3006 / 3006 | 0.3946243 | 0.09928731 | 85.15589 | 4.082389 | 59.452679 |
| 16 | resolved | 3005 / 3005 | 8.386428e-07 | 5.198343e-07 | 0.0001071213 | 4.062000 | 54.849057 |

[rt0_resolved_face_units_16](artifacts/leg_hysing/rt0_resolved_face_units_16.json) · [rt0_capillary_resolved_face_history_16](artifacts/leg_hysing/rt0_capillary_resolved_face_history_16.json) · [rt0_resolved_face_external_errors_16](artifacts/leg_hysing/rt0_resolved_face_external_errors_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_rt0_independent_clocks.py --cells 16 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_extended --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/rt0_resolved_face_units_16.json"
python scripts/verify_rt0_independent_clocks.py --cells 16 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against "$d/rt0_resolved_face_units_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --check-against "$d/rt0_capillary_resolved_face_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_history_16.json" --check-against "$d/rt0_resolved_face_external_errors_16.json"
```
