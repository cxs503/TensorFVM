# Five-column height curvature for reconstructed interface traction

Use fourth-order differentiation of cell-average heights on patches with five complete, consistent columns. On shorter graphs the three-column rule remains active. Unresolved patches retain the local facet fallback. Only curvature supplied to the reconstructed surface-tension jump changes. Keep the Youngs PLIC geometry, liquid-specific coefficients, 2 × 2 RT0 pressure grid and implicit viscous integration fixed. Select `--formulation rt0_matched_specific_jump --fourth-order-jump` in the installed CLI.

Start with the zero-gravity Hysing Case 2 disc of radius 0.25 m and surface tension 1.96 N/m. The exact jump is 7.84 Pa and the equilibrium velocity is zero. Move the centre a quarter cell right and three-eighths up. Take 40 steps of 0.25 ms. The archive also includes the centre, reflected offset and diagonal half-cell offset, and the unforced control.

| Cells/diameter | Three-column pressure error (%) | Five-column pressure error (%) | Three-column peak (mm/s) | Five-column peak (mm/s) |
|---:|---:|---:|---:|---:|
| 8 | +3.7239 | +2.3290 | 0.020613 | 0.046406 |
| 16 | +0.8615 | +0.3353 | 0.015376 | 0.025573 |
| 24 | +0.3526 | +0.0963 | 0.0079263 | 0.01392 |

Restore the standard 0.98 m/s² gravity, start from the centred disc and advance independently to 3 s. The speed RMS is relative to the mean TP2D, FreeLIFE and MooNMD trajectory over 0.01–3 s. At 3 s measure the symmetric difference in gas coverage below 13/16 m against each reference polygon and average the three differences. Source trajectories were run twice. The installed wheel reproduced its accepted steps and physical samples through 0.03 s using density units of 1 and 999 kg/m³.

| Cells/diameter | Three-column speed RMS (mm/s) | Five-column speed RMS (mm/s) | Three-column skirt error (cm²) | Five-column skirt error (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 13.3145 | 13.0426 | 42.9298 | 42.4860 |
| 16 | 9.7411 | 9.8678 | 31.9966 | 31.9966 |

[Three-column moving reference](HYSING-SPECIFIC-INTERFACE-TRACTION.md) · [Three-column static offsets](HYSING-RESTING-DISC-GRID-OFFSETS.md)

[rt0_five_height_resting_offsets](artifacts/leg_hysing/rt0_five_height_resting_offsets.json) · [rt0_five_height_history_8](artifacts/leg_hysing/rt0_five_height_history_8.json) · [rt0_five_height_history_16](artifacts/leg_hysing/rt0_five_height_history_16.json) · [rt0_five_height_cli_1](artifacts/leg_hysing/rt0_five_height_cli_1.json) · [rt0_five_height_cli_999](artifacts/leg_hysing/rt0_five_height_cli_999.json) · [rt0_five_height_moving_errors](artifacts/leg_hysing/rt0_five_height_moving_errors.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_rt0_interface_jump.py
python scripts/verify_hysing_resting_disc_offsets.py --fourth-order-jump --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_resting_offsets.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_history_16.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --density-unit 1 > /tmp/five-height-1.json
cmp /tmp/five-height-1.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_cli_1.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --density-unit 999 > /tmp/five-height-999.json
cmp /tmp/five-height-999.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_cli_999.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_five_height_moving_errors.json
```
