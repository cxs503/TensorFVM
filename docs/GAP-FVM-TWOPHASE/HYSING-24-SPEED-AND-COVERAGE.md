# Refining the speed and coverage leaders to 24 cells per diameter

Select the two models before the 24-cell calculations using the [matched 13-model study](HYSING-TWO-GRID-SPEED-AND-SKIRT.md). At 16 cells per diameter the refined pressure/velocity-kick model has the lowest RMS rise-speed error and the parent pressure/capillary face-work model has the highest equal-group mean skirt coverage. Keep both solvers and their step controllers fixed, change only the parent mesh and repeat both 24-cell runs from rest.

Use Hysing Case 2 with 0.5 m bubble diameter in a 1 × 2 m tank, densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m. Integrate speed RMS relative to the three-group mean over 0.01–3 s. Compute the geometric symmetric difference and the fraction of each original reference polygon covered by the simulated gas below 13/16 m at three seconds. Both new raw histories reproduced byte for byte.

| Model | Cells/diameter | Speed RMS (mm/s) | Mean skirt difference (cm²) | TP2D coverage (%) | FreeLIFE coverage (%) | MooNMD coverage (%) |
|---|---:|---:|---:|---:|---:|---:|
| rt0_subcells2 | 16 | 3.653 | 33.776 | 0.000 | 0.000 | 0.000 |
| rt0_subcells2 | 24 | 2.396 | 44.380 | 2.838 | 0.442 | 0.809 |
| rt0_capillary | 16 | 4.199 | 48.685 | 78.514 | 19.280 | 0.000 |
| rt0_capillary | 24 | 2.333 | 59.252 | 1.233 | 1.125 | 20.498 |

With rt0_subcells2, the speed RMS changes from 3.653 to 2.396 mm/s while mean skirt coverage changes from 0.000% to 1.363%. With rt0_capillary, the speed RMS changes from 4.199 to 2.333 mm/s while mean skirt coverage changes from 32.598% to 7.618%. Coverage measures only the fraction of the external skirt recovered. Check the symmetric difference as well, since spurious gas elsewhere in the lower tank also contributes to shape error.

[rt0_subcells2_history_24](artifacts/leg_hysing/rt0_subcells2_history_24.json) · [rt0_capillary_history_24](artifacts/leg_hysing/rt0_capillary_history_24.json) · [rt0_24_speed_and_coverage_leaders](artifacts/leg_hysing/rt0_24_speed_and_coverage_leaders.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_subcells2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_history_24.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_capillary --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_24.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subcells2_history_24.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_24_speed_and_coverage_leaders.json
```
