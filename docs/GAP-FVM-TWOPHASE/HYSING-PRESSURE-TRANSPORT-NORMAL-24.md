# Refining matched pressure and transport normals to 24 cells per diameter

Run the full Hysing Case 2 for 3 s in a 1 × 2 m tank with a 0.5 m diameter bubble, liquid/gas densities 1000/1 kg/m³, dynamic viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. Both trials use Youngs transport and the same parent RT0 pressure projection and capillary face work. The control uses ELVIRA to orient the phase cuts for the pressure mass and gravity integrals. The matched trial takes the normal reconstruction method from the transport configuration at each solve. The force discretization, time-step controller and initial fractions are shared.

Integrate the rise-speed RMS relative to the TP2D, FreeLIFE and MooNMD mean from 0.01 to 3 s. At 3 s clip the original contours below y = 13/16 m and compute the area of the symmetric difference. Coverage divides the common skirt area by each group's own reference area. Each new trajectory was run twice from rest and compared byte for byte. The separate flat-layer regression compares both pressure reconstructions with a dense mixed solve and the analytical hydrostatic pressure at density contrasts up to 1000.

| Cells/diameter | Model | Speed RMS (mm/s) | Mean skirt difference (cm²) | TP2D coverage (%) | FreeLIFE (%) | MooNMD (%) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | rt0_capillary | 16.337 | 175.945 | 96.603 | 50.244 | 6.700 |
| 8 | rt0_matched_capillary | 16.311 | 170.439 | 100.000 | 53.617 | 10.052 |
| 16 | rt0_capillary | 4.199 | 48.685 | 78.514 | 19.280 | 0.000 |
| 16 | rt0_matched_capillary | 4.144 | 56.210 | 53.660 | 4.983 | 0.000 |
| 24 | rt0_capillary | 2.333 | 59.252 | 1.233 | 1.125 | 20.498 |
| 24 | rt0_matched_capillary | 2.217 | 54.182 | 0.000 | 5.014 | 26.414 |

At 8 cells/diameter, switching only the pressure normal changes the speed RMS from 16.337 to 16.311 mm/s, the mean skirt symmetric difference from 175.945 to 170.439 cm², and mean coverage from 51.182% to 54.556%. At 16 cells/diameter, switching only the pressure normal changes the speed RMS from 4.199 to 4.144 mm/s, the mean skirt symmetric difference from 48.685 to 56.210 cm², and mean coverage from 32.598% to 19.548%. At 24 cells/diameter, switching only the pressure normal changes the speed RMS from 2.333 to 2.217 mm/s, the mean skirt symmetric difference from 59.252 to 54.182 cm², and mean coverage from 7.618% to 10.476%. The comparison covers these three grids and this capillary model.

[rt0_capillary_history_8](artifacts/leg_hysing/rt0_capillary_history_8.json) · [rt0_matched_capillary_history_8](artifacts/leg_hysing/rt0_matched_capillary_history_8.json) · [rt0_capillary_history_16](artifacts/leg_hysing/rt0_capillary_history_16.json) · [rt0_matched_capillary_history_16](artifacts/leg_hysing/rt0_matched_capillary_history_16.json) · [rt0_capillary_history_24](artifacts/leg_hysing/rt0_capillary_history_24.json) · [rt0_matched_capillary_history_24](artifacts/leg_hysing/rt0_matched_capillary_history_24.json) · [rt0_matched_pressure_transport_three_grids](artifacts/leg_hysing/rt0_matched_pressure_transport_three_grids.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python -m pytest -q tests/test_rt0_pressure.py
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_matched_capillary --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_24.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_24.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_pressure_transport_three_grids.json
```
