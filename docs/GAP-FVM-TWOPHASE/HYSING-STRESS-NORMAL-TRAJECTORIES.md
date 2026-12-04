# Inherited and independently reconstructed stress normals in the rising Hysing bubble

Use Case 2 in the 1 × 2 m tank, 0.5 m initial bubble, gas/liquid densities 1/1000 kg/m³, viscosities 0.1/10 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Keep relative material momentum, pressure basis, subcell inertia, strain operator and wall conditions fixed. Use the same Youngs parent geometry and identical resolved phase fractions. For planar viscous traction, either reconstruct an ELVIRA normal from the child fractions or use the pressure reconstruction normal inherited from the parent. Each trajectory chooses its stable physical time steps and reaches 3 s. Compare the rise-speed RMS against the mean of the TP2D, FreeLIFE and MooNMD histories and the skirt symmetric differences against their individual terminal polygons below 13/16 m.

| Cells/diameter | Stress normal | Steps | Speed RMS (mm/s) | Skirt area (cm²) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|
| 8 | refit | 743 | 13.0365 | 0.0000 | 31.9966 |
| 8 | inherited | 744 | 12.6695 | 0.0000 | 31.9966 |
| 16 | refit | 2967 | 13.1547 | 2.3505 | 34.3471 |
| 16 | inherited | 2966 | 12.8838 | 0.0264 | 32.0229 |

[Analytical inclined-layer and physical unit controls](HYSING-PRESSURE-ALIGNED-STRESS.md) · [Fixed pressure-grid comparison](HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md)

[rt0_stress_refit_history_8](artifacts/leg_hysing/rt0_stress_refit_history_8.json) · [rt0_stress_inherited_history_8](artifacts/leg_hysing/rt0_stress_inherited_history_8.json) · [rt0_stress_refit_history_16](artifacts/leg_hysing/rt0_stress_refit_history_16.json) · [rt0_stress_inherited_history_16](artifacts/leg_hysing/rt0_stress_inherited_history_16.json) · [rt0_stress_normal_trajectories](artifacts/leg_hysing/rt0_stress_normal_trajectories.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --planar-viscous-stress --check-against "$archive/rt0_stress_refit_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --pressure-aligned-stress --check-against "$archive/rt0_stress_inherited_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --planar-viscous-stress --check-against "$archive/rt0_stress_refit_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --pressure-aligned-stress --check-against "$archive/rt0_stress_inherited_history_16.json"
python scripts/compare_hysing_stress_normals.py "$ref" "$archive" --check-against "$archive/rt0_stress_normal_trajectories.json"
```
