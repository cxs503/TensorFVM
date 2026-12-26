# ELVIRA parent geometry and viscous stress normals in Hysing Case 2

Use Case 2 in the 1 × 2 m tank, 0.5 m initial bubble, gas/liquid densities 1/1000 kg/m³, viscosities 0.1/10 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Keep relative material momentum, pressure basis, subcell inertia, strain operator and wall conditions fixed. Use ELVIRA for parent interface reconstruction in both trajectories. The two runs evolve independently. For planar viscous traction, either reconstruct an ELVIRA normal from the child fractions or use the pressure reconstruction normal inherited from the parent. Each trajectory chooses its stable physical time steps and reaches 3 s. Compare the rise-speed RMS against the mean of the TP2D, FreeLIFE and MooNMD histories and the skirt symmetric differences against their individual terminal polygons below 13/16 m.

| Cells/diameter | Stress normal | Steps | Speed RMS (mm/s) | Skirt area (cm²) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|
| 8 | refit | 742 | 13.0829 | 0.2787 | 32.2753 |
| 8 | inherited | 743 | 13.2701 | 0.0558 | 32.0524 |
| 16 | refit | 2965 | 13.0786 | 0.3532 | 32.3498 |
| 16 | inherited | 2963 | 12.8662 | 0.1757 | 32.1723 |

[Analytical inclined-layer and physical unit controls](HYSING-PRESSURE-ALIGNED-STRESS.md) · [Fixed pressure-grid comparison](HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md)

[rt0_elvira_stress_refit_history_8](artifacts/leg_hysing/rt0_elvira_stress_refit_history_8.json) · [rt0_elvira_stress_inherited_history_8](artifacts/leg_hysing/rt0_elvira_stress_inherited_history_8.json) · [rt0_elvira_stress_refit_history_16](artifacts/leg_hysing/rt0_elvira_stress_refit_history_16.json) · [rt0_elvira_stress_inherited_history_16](artifacts/leg_hysing/rt0_elvira_stress_inherited_history_16.json) · [rt0_elvira_stress_normal_trajectories](artifacts/leg_hysing/rt0_elvira_stress_normal_trajectories.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --transport-reconstruction elvira --planar-viscous-stress --check-against "$archive/rt0_elvira_stress_refit_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --transport-reconstruction elvira --pressure-aligned-stress --check-against "$archive/rt0_elvira_stress_inherited_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --transport-reconstruction elvira --planar-viscous-stress --check-against "$archive/rt0_elvira_stress_refit_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --transport-reconstruction elvira --pressure-aligned-stress --check-against "$archive/rt0_elvira_stress_inherited_history_16.json"
python scripts/compare_hysing_stress_normals.py "$ref" "$archive" --reconstruction elvira --check-against "$archive/rt0_elvira_stress_normal_trajectories.json"
```
