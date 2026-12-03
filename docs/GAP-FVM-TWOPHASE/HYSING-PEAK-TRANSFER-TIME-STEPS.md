# Time-step sensitivity around peak gas transport in Hysing Case 2

Use the matched Youngs pressure/transport normal and the full published 1 × 2 m tank, 0.5 m bubble, liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa s, gravity 0.98 m/s² and tension 1.96 N/m. The [directional transport study](HYSING-SKIRT-TRANSFER-WINDOWS.md) found maximum net upward transfer at the 13/16 m face near 1.75–2.0 s on both 16 and 24 cells/diameter. On each grid halve the stable time step for accepted starts in [1.5, 2.25) s. Resume the unmodified stability estimate afterwards. Leave all spatial fluxes, force operators and the final 3 s endpoint fixed.

Check the entire common prefix before the first refined step, including the actual clock and four physical observations. Repeat both refined trajectories from rest. Compare with TP2D, FreeLIFE and MooNMD over the original time samples and geometries. The speed column is RMS relative to the three-group mean. The last two columns report the mean geometric symmetric difference in the skirt and the excess after imposing the simulated area. This tests sensitivity to the specified time window on each grid.

| Cells/diameter | Clock | Common prefix steps | Total steps | Speed RMS (mm/s) | Skirt difference (cm²) | Fixed-area excess (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | control | 1486 | 3006 | 4.1444 | 56.2095 | 21.2075 |
| 16 | half_step_window | 1486 | 3763 | 4.1574 | 56.3909 | 21.3589 |
| 24 | control | 3324 | 6696 | 2.2169 | 54.1818 | 21.1887 |
| 24 | half_step_window | 3324 | 8379 | 2.1959 | 59.2732 | 24.3703 |

[rt0_matched_capillary_peak_window_16](artifacts/leg_hysing/rt0_matched_capillary_peak_window_16.json) · [rt0_matched_capillary_peak_window_24](artifacts/leg_hysing/rt0_matched_capillary_peak_window_24.json) · [rt0_peak_transfer_time_steps](artifacts/leg_hysing/rt0_peak_transfer_time_steps.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_matched_capillary --time-refinement 1.5 2.25 .5 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_peak_window_16.json
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 24 --model rt0_matched_capillary --time-refinement 1.5 2.25 .5 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_matched_capillary_peak_window_24.json
python scripts/compare_hysing_peak_transfer_steps.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_peak_transfer_time_steps.json
```
