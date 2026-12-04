# Viscosity integration on a fixed 2×2 Hysing pressure subgrid

Use Case 2 in the 1 × 2 m tank, 0.5 m initial bubble, gas/liquid densities 1/1000 kg/m³, viscosities 0.1/10 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Keep relative material momentum, pressure basis, subcell inertia, strain operator and wall conditions fixed. Change only the liquid fraction used to weight the mixture viscosity. Each trajectory chooses its stable physical time steps and reaches 3 s. Compare the rise-speed RMS against the mean of the TP2D, FreeLIFE and MooNMD histories and the skirt symmetric differences against their individual terminal polygons below 13/16 m.

| Cells/diameter | Viscosity sampling | Steps | Speed RMS (mm/s) | Skirt area (cm²) | Mean skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|
| 8 | subcell | 744 | 11.9765 | 5.2119 | 36.1241 |
| 8 | parent | 748 | 14.2271 | 5.8997 | 36.6720 |
| 16 | subcell | 2955 | 9.4373 | 0.0000 | 31.9966 |
| 16 | parent | 2951 | 8.3384 | 0.0000 | 31.9966 |

[Analytical inclined-layer and physical unit controls](HYSING-SUBCELL-VISCOSITY-LAYERS.md) · [Fixed pressure-grid comparison](HYSING-IMPLICIT-PRESSURE-SUBCELLS-24.md)

[rt0_parent_viscosity_history_8](artifacts/leg_hysing/rt0_parent_viscosity_history_8.json) · [rt0_parent_viscosity_history_16](artifacts/leg_hysing/rt0_parent_viscosity_history_16.json) · [rt0_parent_viscosity_trajectories](artifacts/leg_hysing/rt0_parent_viscosity_trajectories.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --check-against "$archive/rt0_matched_specific_clock_subcells2_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --parent-viscosity --check-against "$archive/rt0_parent_viscosity_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --check-against "$archive/rt0_matched_specific_clock_subcells2_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --parent-viscosity --check-against "$archive/rt0_parent_viscosity_history_16.json"
python scripts/compare_hysing_viscosity_histories.py "$ref" "$archive" --check-against "$archive/rt0_parent_viscosity_trajectories.json"
```
