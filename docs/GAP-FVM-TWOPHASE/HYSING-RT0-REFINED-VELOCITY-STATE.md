# Carry refined velocity between Hysing Stokes projections

Select `make_hysing_subface_solver(2, cells, retain_refined_velocity=True)`. Start from the last accepted refined MAC field. Add the RT0 prolongation of the difference between the new parent predictor and the old parent face means. This gives the incoming predictor its prescribed parent flux while retaining its previously resolved child-scale velocity. Project with the current PLIC phase geometry. Only an accepted step replaces the history. Replacing the step-start parent velocity externally discards its associated child state for that step.

## Independent controls

In a free-slip metre square, integrate eight 0.005 s viscous steps from two streamfunction modes on refinements 2, 4 and 8. For the homogeneous controls compare with the exact exponential decay derived in [the vortex benchmark](RT0-REFINED-VORTEX-RETENTION.md). For both the homogeneous and horizontal two-layer configurations, independently march the full grid with no restriction or history transfer. The two-layer density and viscosity pairs are 1/1000 kg/m³ and 0.1/10 Pa·s from bottom to top. Compare every accepted fine face and the corresponding parent pressure averages. Across the twelve runs the maximum velocity difference is 0 m/s and the maximum pressure difference is 3.221e-15 Pa.

## Hysing Case 2

Release a 0.5 m gas disc in a 1 × 2 m tank under 0.98 m/s² gravity and 1.96 N/m surface tension. Use the same liquid and gas materials as in the two-layer control, retain the same 2 × 2 pressure grid and use the same half-face phase transport in both paths. Each model advances independently to three seconds. Speed RMS uses the union of time knots over 0.01–3 s. Measure geometric gas overlap below 13/16 m at 3 s. Both retained histories and all controls have independently repeated byte-identical outputs.

| Cells per diameter | History | Reference | Speed RMS (mm/s) | Skirt difference (cm²) | Intersection (cm²) |
|---:|---|---|---:|---:|---:|
| 8 | restart | TP2D | 14.4261 | 27.2002 | 0.0000 |
| 8 | restart | FreeLIFE | 11.5577 | 54.3643 | 1.3449 |
| 8 | restart | MooNMD | 12.0927 | 26.4571 | 0.3607 |
| 8 | retain | TP2D | 8.0761 | 30.8476 | 0.0000 |
| 8 | retain | FreeLIFE | 7.2841 | 60.5790 | 0.0613 |
| 8 | retain | MooNMD | 6.5307 | 30.8258 | 0.0000 |
| 16 | restart | TP2D | 11.1455 | 22.0525 | 0.0000 |
| 16 | restart | FreeLIFE | 10.0442 | 51.9065 | 0.0000 |
| 16 | restart | MooNMD | 8.8805 | 22.0307 | 0.0000 |
| 16 | retain | TP2D | 4.0826 | 22.0525 | 0.0000 |
| 16 | retain | FreeLIFE | 6.3430 | 51.9065 | 0.0000 |
| 16 | retain | MooNMD | 3.9631 | 22.0307 | 0.0000 |

| Cells per diameter | Model | Speed RMS to reference mean (mm/s) | Simulated skirt (cm²) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|
| 8 | rt0_subcell_face_transport | 12.5547 | 5.1477 | 36.0072 |
| 8 | rt0_retained_subcell_transport | 6.9730 | 8.7951 | 40.7508 |
| 16 | rt0_subcell_face_transport | 9.8134 | 0.0000 | 31.9966 |
| 16 | rt0_retained_subcell_transport | 4.3796 | 0.0000 | 31.9966 |

[rt0_refined_velocity_state_controls](artifacts/leg_hysing/rt0_refined_velocity_state_controls.json) · [rt0_retained_velocity_history_8](artifacts/leg_hysing/rt0_retained_velocity_history_8.json) · [rt0_retained_velocity_history_16](artifacts/leg_hysing/rt0_retained_velocity_history_16.json) · [rt0_retained_velocity_consensus](artifacts/leg_hysing/rt0_retained_velocity_consensus.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_rt0_velocity_state.py
python scripts/verify_rt0_velocity_state.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_refined_velocity_state_controls.json
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --retain-refined-velocity --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_retained_velocity_history_8.json
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --retain-refined-velocity --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_retained_velocity_history_16.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_retained_velocity_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_subface_transport_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_retained_velocity_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_retained_velocity_consensus.json
```
