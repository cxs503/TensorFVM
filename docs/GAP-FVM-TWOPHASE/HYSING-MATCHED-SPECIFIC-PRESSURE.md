# Matching pressure and material geometry with implicit liquid-specific stress

Use `--formulation rt0_matched_specific_clock` on the installed Hysing solver. This keeps the relative material momentum, liquid-specific time estimator and coupled implicit viscous work from the default `rt0_specific_clock`; the phase geometry used in pressure assembly now takes the material transport normal. Both trajectories below use Youngs transport. The baseline keeps ELVIRA for pressure geometry. Use `--canonical-material-units` to form phase ratios from the SI material table before computational scaling.

Release a 0.5 m bubble from rest in the 1 × 2 m Case 2 tank. Densities are 1000/1 kg/m³, viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. Repeat the complete 8- and 16-cell trajectories on independently accepted clocks. Compare velocity to the mean TP2D, FreeLIFE and MooNMD history between 0.01 and 3 s. At 3 s compare the skirt below 13/16 m with each independently integrated polygon. Coverage is shared gas area divided by the reference skirt area.

| Cells/diameter | Formulation | Steps | Speed RMS (mm/s) | Mean skirt difference (cm²) | TP2D / FreeLIFE / MooNMD coverage (%) |
|---:|---|---:|---:|---:|---|
| 8 | rt0_specific_clock | 766 | 14.332 | 172.964 | 60.87 / 43.58 / 26.44 |
| 8 | rt0_matched_specific_clock | 766 | 14.696 | 171.425 | 75.93 / 41.56 / 17.16 |
| 16 | rt0_specific_clock | 2996 | 4.796 | 59.164 | 69.54 / 11.15 / 0.00 |
| 16 | rt0_matched_specific_clock | 2996 | 4.864 | 59.722 | 63.83 / 7.81 / 0.00 |

Install the wheel outside the source checkout, then run the matched formulation at 8 cells/diameter with density units 1 and 999 kg/m³. The 78 physical samples including their accepted-time brackets are identical between the two units. Their maximum difference from interpolated source values is 2.22e-16 in the respective SI units. Both complete matched trajectories repeat byte for byte. The unit check applies to the sampled trajectories and the specified conversions.

[rt0_matched_specific_clock_history_8](artifacts/leg_hysing/rt0_matched_specific_clock_history_8.json) · [rt0_matched_specific_clock_history_16](artifacts/leg_hysing/rt0_matched_specific_clock_history_16.json) · [rt0_matched_specific_cli_density_1](artifacts/leg_hysing/rt0_matched_specific_cli_density_1.json) · [rt0_matched_specific_cli_density_999](artifacts/leg_hysing/rt0_matched_specific_cli_density_999.json) · [rt0_matched_specific_comparison](artifacts/leg_hysing/rt0_matched_specific_comparison.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_rt0_formulations.py tests/test_hysing_canonical_material_units.py
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_matched_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_clock_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_matched_specific_clock --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_clock_history_16.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 1 --canonical-material-units --formulation rt0_matched_specific_clock > /tmp/matched-specific-1.json
cmp /tmp/matched-specific-1.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_cli_density_1.json
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end 3 --density-unit 999 --canonical-material-units --formulation rt0_matched_specific_clock > /tmp/matched-specific-999.json
cmp /tmp/matched-specific-999.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_cli_density_999.json
python scripts/compare_hysing_matched_specific.py "$ref" "$archive" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_specific_comparison.json
```
