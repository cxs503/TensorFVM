# Refining the implicit pressure and viscous space inside each transported cell

Use `--pressure-refinement 2` to assemble RT0 pressure and implicit viscous work on a 2 × 2 subgrid per original cell. Keep the Youngs PLIC transport grid, relative material momentum, matched pressure normal and physical timestep estimator fixed. Reconstruct the phase geometry on the parent mesh, clip it into the children, and restrict child face velocities and pressures to parent averages after the mixed solve. The named `rt0_subcells2` formulation retains its prescribed refinement. Existing analytic layered hydrostatic, manufactured pressure-gradient work and independently assembled mixed-system tests check the pressure projection.

Start the 0.5 m diameter Case 2 bubble from rest in a 1 × 2 m tank, densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s², tension 1.96 N/m. Use each formulation's accepted physical clock through 3 s. Compare the speed RMS against the mean TP2D, FreeLIFE and MooNMD histories on 0.01–3 s and integrate the symmetric difference below 13/16 m against their individual terminal polygons. The single-pressure-cell rows use the [existing matched-pressure histories](HYSING-MATCHED-SPECIFIC-PRESSURE.md).

| Transport cells/diameter | Pressure subcells/axis | Steps | Speed RMS (mm/s) | Mean skirt error (cm²) | TP2D / FreeLIFE / MooNMD (cm²) | Covered reference skirt area in the same order (%) |
|---:|---:|---:|---:|---:|---|---|
| 8 | 1 | 766 | 14.6961 | 171.4248 | 156.055 / 176.257 / 181.963 | 75.93 / 41.56 / 17.16 |
| 8 | 2 | 744 | 11.9765 | 36.1241 | 27.264 / 54.560 / 26.548 | 0.00 / 2.46 / 1.58 |
| 16 | 1 | 2996 | 4.8639 | 59.7221 | 33.713 / 83.608 / 61.845 | 63.83 / 7.81 / 0.00 |
| 16 | 2 | 2955 | 9.4373 | 31.9966 | 22.052 / 51.906 / 22.031 | 0.00 / 0.00 / 0.00 |

Two independently started refined trajectories on each grid gave identical records. Installed wheel runs at 8 cells/diameter, with density units of 1 and 999 kg/m³ and canonical material assembly, agreed at all 78 physical samples including their time brackets. The maximum absolute observation difference from the corresponding SI source history was 1.11e-16 in the respective physical units.

[rt0_matched_specific_clock_subcells2_history_8](artifacts/leg_hysing/rt0_matched_specific_clock_subcells2_history_8.json) · [rt0_matched_specific_clock_subcells2_history_16](artifacts/leg_hysing/rt0_matched_specific_clock_subcells2_history_16.json) · [rt0_implicit_subcells_cli_1](artifacts/leg_hysing/rt0_implicit_subcells_cli_1.json) · [rt0_implicit_subcells_cli_999](artifacts/leg_hysing/rt0_implicit_subcells_cli_999.json) · [rt0_implicit_subcells_comparison](artifacts/leg_hysing/rt0_implicit_subcells_comparison.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_rt0_pressure.py
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_clock_subcells2_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_matched_specific_clock --relative-momentum --pressure-refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_clock_subcells2_history_16.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 1 --canonical-material-units --formulation rt0_matched_specific_clock --pressure-refinement 2 > /tmp/rt0-subcells-density-1.json
cmp /tmp/rt0-subcells-density-1.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_implicit_subcells_cli_1.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 999 --canonical-material-units --formulation rt0_matched_specific_clock --pressure-refinement 2 > /tmp/rt0-subcells-density-999.json
cmp /tmp/rt0-subcells-density-999.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_implicit_subcells_cli_999.json
python scripts/compare_hysing_implicit_subcells.py "$ref" "$archive" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_implicit_subcells_comparison.json
```
