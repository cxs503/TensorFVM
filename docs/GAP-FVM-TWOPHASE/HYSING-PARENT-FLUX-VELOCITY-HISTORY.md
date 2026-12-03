# Parent-face transport and pressure-subcell velocity history

Release a 0.5 m gas disc in a 1 × 2 m tank and advance Hysing Case 2 to 3 s. The gas/liquid densities are 1/1000 kg/m³, the viscosities 0.1/10 Pa·s, surface tension 1.96 N/m and gravity 0.98 m/s². Every run uses a 2 × 2 Stokes pressure subdivision of each transport cell. The first switch supplies geometric phase transport with either the whole-face mean or both half-face velocities. The second either reconstructs the incoming fine velocity from its parent or preserves the last accepted fine-scale component. Each run selects its own stable steps.

Compare rise speed to the TP2D, FreeLIFE and MooNMD mean on the union of time knots from 0.01 to 3 s. Integrate the gas area below 13/16 m and the symmetric difference against each of the three terminal reference polygons. The table reports the arithmetic mean of the three area differences.

| Cells/diameter | Phase flux | Velocity history | Speed RMS (mm/s) | Simulated skirt (cm²) | Mean skirt error (cm²) |
|---:|---|---|---:|---:|---:|
| 8 | parent | restart | 12.5844 | 5.9520 | 36.7004 |
| 8 | split | restart | 12.5547 | 5.1477 | 36.0072 |
| 8 | parent | retain | 7.5698 | 53.6421 | 70.1987 |
| 8 | split | retain | 6.9730 | 8.7951 | 40.7508 |
| 16 | parent | restart | 9.7807 | 0.0000 | 31.9966 |
| 16 | split | restart | 9.8134 | 0.0000 | 31.9966 |
| 16 | parent | retain | 4.7648 | 11.3298 | 42.8255 |
| 16 | split | retain | 4.3796 | 0.0000 | 31.9966 |

At 16 cells per diameter the retained parent-face run puts 11.3298 cm² of gas below the skirt cut. Of that area 0.0000, 0.5829 and 0.1685 cm² overlap the TP2D, FreeLIFE and MooNMD skirts, respectively. The mean symmetric difference exceeds the best attainable value at this gas area by 14.6055 cm². The remaining error includes displacement of the simulated gas relative to the reference skirts.


Two equal and opposite half-face speeds give zero net volume transport. If the upper and lower halves contain different materials, their phase fluxes can still be nonzero. The analytic regression compares this transfer with the zero transfer obtained by supplying the face mean. An independent fine-grid vortex regression checks the velocity carried between projections. The four parent-face observations each reproduced byte for byte on a second integration. The split-face branches are the [previously archived trajectories](HYSING-RT0-REFINED-VELOCITY-STATE.md).

[rt0_parent_flux_restart_history_8](artifacts/leg_hysing/rt0_parent_flux_restart_history_8.json) · [rt0_parent_flux_retain_history_8](artifacts/leg_hysing/rt0_parent_flux_retain_history_8.json) · [rt0_parent_flux_restart_history_16](artifacts/leg_hysing/rt0_parent_flux_restart_history_16.json) · [rt0_parent_flux_retain_history_16](artifacts/leg_hysing/rt0_parent_flux_retain_history_16.json) · [rt0_parent_flux_velocity_history_comparison](artifacts/leg_hysing/rt0_parent_flux_velocity_history_comparison.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_subface_transport.py tests/test_rt0_velocity_state.py
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --parent-face-transport --check-against "$archive/rt0_parent_flux_restart_history_8.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 8 --parent-face-transport --retain-refined-velocity --check-against "$archive/rt0_parent_flux_retain_history_8.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --parent-face-transport --check-against "$archive/rt0_parent_flux_restart_history_16.json"
python scripts/verify_hysing_rt0_subfaces.py "$ref" --cells 16 --parent-face-transport --retain-refined-velocity --check-against "$archive/rt0_parent_flux_retain_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$archive/rt0_parent_flux_restart_history_8.json" "$archive/rt0_subface_transport_history_8.json" "$archive/rt0_parent_flux_retain_history_8.json" "$archive/rt0_retained_velocity_history_8.json" "$archive/rt0_parent_flux_restart_history_16.json" "$archive/rt0_subface_transport_history_16.json" "$archive/rt0_parent_flux_retain_history_16.json" "$archive/rt0_retained_velocity_history_16.json" --check-against "$archive/rt0_parent_flux_velocity_history_comparison.json"
```
