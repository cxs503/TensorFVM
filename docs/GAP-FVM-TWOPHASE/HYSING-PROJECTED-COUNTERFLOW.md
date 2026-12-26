# Material momentum on projected half faces in Hysing Case 2

The 0.5 m bubble rises in a 1 × 2 m tank. Gas and liquid densities are 1 and 1000 kg/m³, dynamic viscosities are 0.1 and 10 Pa·s, surface tension is 1.96 N/m and gravity is 0.98 m/s². Keep both projected half-face speeds, retained fine-grid velocity, and the 2×2 Stokes subdivision fixed. Change only whether the material momentum update uses signed net phase transfer or retains both directional transfers. Both variants use the same adaptive time-step rule.

In a pure liquid, prescribe equal opposing half-face speeds of magnitude 1 m/s. For a 1 m/s unit tangential pulse and a Courant number of 0.2, the half streams transfer 0.1 m/s across each pulse edge in opposite directions. The analytic regression checks both edge gains and losses, the pulse interior, and constant liquid fraction. Net donors predict no transfer in this example.

Compare the 0.01–3 s rise-speed trajectory against the mean of the TP2D, FreeLIFE and MooNMD records. Below a height of 13/16 m, compare the 3 s reconstructed outline against each reference polygon and average their three areas of symmetric difference. The two new integrations at each resolution reproduced byte for byte on a second run.

| Cells per diameter | Momentum donors | Speed RMS (mm/s) | Skirt area (cm²) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|
| 8 | net | 6.9730 | 8.7951 | 40.7508 |
| 8 | directional | 6.7999 | 8.8539 | 40.8505 |
| 16 | net | 4.3796 | 0.0000 | 31.9966 |
| 16 | directional | 4.3812 | 0.0000 | 31.9966 |

[rt0_retained_velocity_history_8](artifacts/leg_hysing/rt0_retained_velocity_history_8.json) · [rt0_projected_counterflow_8](artifacts/leg_hysing/rt0_projected_counterflow_8.json) · [rt0_retained_velocity_history_16](artifacts/leg_hysing/rt0_retained_velocity_history_16.json) · [rt0_projected_counterflow_16](artifacts/leg_hysing/rt0_projected_counterflow_16.json) · [rt0_projected_counterflow_comparison](artifacts/leg_hysing/rt0_projected_counterflow_comparison.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_subface_transport.py tests/test_rt0_velocity_state.py
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --retain-refined-velocity --check-against "$archive/rt0_retained_velocity_history_8.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --retain-refined-velocity --directional-momentum --check-against "$archive/rt0_projected_counterflow_8.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --retain-refined-velocity --check-against "$archive/rt0_retained_velocity_history_16.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --retain-refined-velocity --directional-momentum --check-against "$archive/rt0_projected_counterflow_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$archive/rt0_retained_velocity_history_8.json" "$archive/rt0_projected_counterflow_8.json" "$archive/rt0_retained_velocity_history_16.json" "$archive/rt0_projected_counterflow_16.json" --check-against "$archive/rt0_projected_counterflow_comparison.json"
```
