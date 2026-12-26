# Surface-tension work on the reconstructed Hysing interface

In the installed RT0 solver select `--formulation rt0_matched_specific_jump` to integrate capillary traction against the transported Youngs PLIC geometry. At each parent vertex form the average of incident height-parabola cell curvatures, weighted by α(1−α) with arithmetic fallback at pure vertices. Use surface tension per unit liquid density to form the pressure jump and its bilinear extension. The [independent planar and wave checks](RT0-INTERFACE-PRESSURE-JUMP.md) test the weak force integration. The three-step resting-disc test checks the recovered Laplace pressure in two sets of physical units. The coupled solver keeps the relative material momentum, implicit viscosity, pressure normal, transport grid and timestep estimator of its face-work control.

Start the 0.5 m Case 2 bubble in the 1 × 2 m Hysing tank. Use densities 1/1000 kg/m³ (gas/liquid), viscosities 0.1/10 Pa·s, surface tension 1.96 N/m and gravity 0.98 m/s². Keep the 2 × 2 pressure subdivision at both transport resolutions. Evolve to 3 s, evaluate speed against the TP2D, FreeLIFE and MooNMD trajectory mean, and integrate terminal skirt symmetric differences below 13/16 m on each individual reference polygon.

| Cells/diameter | Capillary work | Steps | Speed RMS (mm/s) | Mean skirt error (cm²) | Reference skirt coverage TP2D / FreeLIFE / MooNMD (%) |
|---:|---|---:|---:|---:|---|
| 8 | face | 744 | 11.9765 | 36.1241 | 0.00 / 2.46 / 1.58 |
| 8 | interface | 752 | 13.3145 | 42.9298 | 0.00 / 4.82 / 3.83 |
| 16 | face | 2955 | 9.4373 | 31.9966 | 0.00 / 0.00 / 0.00 |
| 16 | interface | 2948 | 9.7411 | 31.9966 | 0.00 / 0.00 / 0.00 |

On the 16-cell grid the area of simulated gas below the skirt cut, recovered from the polygon unions, intersections and independent reference areas, is 2.68e-11 cm² with face work and 2.73e-11 cm² with interface work. The symmetric difference therefore mostly measures missing reference gas.

Each interface trajectory was reproduced independently. At 8 cells/diameter the installed wheel matched all 78 observation brackets and physical samples at density units of 1 and 999 kg/m³. Maximum source-to-wheel observation difference was 1.11e-16 in the corresponding physical units.

[rt0_matched_specific_jump_subcells2_history_8](artifacts/leg_hysing/rt0_matched_specific_jump_subcells2_history_8.json) · [rt0_matched_specific_jump_subcells2_history_16](artifacts/leg_hysing/rt0_matched_specific_jump_subcells2_history_16.json) · [rt0_specific_jump_cli_1](artifacts/leg_hysing/rt0_specific_jump_cli_1.json) · [rt0_specific_jump_cli_999](artifacts/leg_hysing/rt0_specific_jump_cli_999.json) · [rt0_specific_jump_comparison](artifacts/leg_hysing/rt0_specific_jump_comparison.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_rt0_pressure.py tests/test_rt0_interface_jump.py
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_jump_subcells2_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_jump_subcells2_history_16.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 1 --canonical-material-units --formulation rt0_matched_specific_jump --pressure-refinement 2 > /tmp/rt0-subcells-density-1.json
cmp /tmp/rt0-subcells-density-1.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_jump_cli_1.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 999 --canonical-material-units --formulation rt0_matched_specific_jump --pressure-refinement 2 > /tmp/rt0-subcells-density-999.json
cmp /tmp/rt0-subcells-density-999.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_jump_cli_999.json
python scripts/compare_hysing_implicit_subcells.py "$ref" "$archive" --compare-interface-work --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_jump_comparison.json
```
