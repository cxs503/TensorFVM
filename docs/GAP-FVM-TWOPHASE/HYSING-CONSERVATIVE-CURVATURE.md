# Conservative exchange of curvature between adjacent mixed cells

Compare the five-height interface jump with one optional smoothing pass before interpolation to vertices. For each cut cell set w=α(1−α). For every shared edge transfer min(wᵢ,wⱼ)(κⱼ−κᵢ)/8 to the first cell's weighted curvature and its negative to the second. All transfers use the original field. Pure cells exchange nothing. With at most four neighbours the new curvature is a convex combination, and the sum of wκ is preserved to roundoff. The weights are dimensionless mixture weights. Use `--smooth-jump` with the reconstructed interface-traction formulation.

Use the Hysing Case 2 0.5 m diameter disc at zero gravity and an exact jump of 7.84 Pa. Compare the initial jump on the analytic circumference, then run 40 fixed 0.25 ms steps and measure pressure and spatial peak speed. The table uses the quarter-cell right, three-eighths-cell up offset. For the moving case start from the standard centred initial condition, use gravity 0.98 m/s² and compare against the TP2D, FreeLIFE and MooNMD records. Report rise-speed RMS over 0.01–3 s and mean skirt symmetric difference at 3 s. Use two pressure subcells per axis. Every new circle, stationary and moving record was reproduced on a second independent run. CLI outputs at density units of 1 and 999 kg/m³ agree in physical samples.

| Cells/diameter | Curvature | Circle spread (Pa) | Circle RMS (Pa) | Final pressure error (%) | Resting peak (mm/s) | Rise RMS (mm/s) | Skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | original | 0.17656 | 0.24411 | 2.32898 | 0.04641 | 13.04259 | 42.48601 |
| 8 | smoothed | 0.16873 | 0.23852 | 2.32452 | 0.04259 | 13.02106 | 42.60824 |
| 16 | original | 0.04212 | 0.04849 | 0.33534 | 0.02557 | 9.86783 | 31.99657 |
| 16 | smoothed | 0.04102 | 0.04758 | 0.33671 | 0.02438 | 9.85010 | 31.99657 |
| 24 | original | 0.01597 | 0.01782 | 0.09626 | 0.01392 | — | — |
| 24 | smoothed | 0.01574 | 0.01762 | 0.09631 | 0.01350 | — | — |

Also check a nonuniform analytic jump on z=0.5+0.07 cos(2πx+φ) m at wavelength 1 m. Integrate the squared difference from σ(−z″)/(1+z′²)^(3/2) by arclength on 0.125–0.875 m. Split at every grid crossing. Both Gauss rules and two full replays agree.

| Cells/wavelength | Phase (rad) | Original RMS (Pa) | Smoothed RMS (Pa) |
|---:|---:|---:|---:|
| 32 | 0.0 | 0.102048 | 0.129312 |
| 32 | 0.31 | 0.097601 | 0.122789 |
| 64 | 0.0 | 0.049680 | 0.062863 |
| 64 | 0.31 | 0.048419 | 0.061538 |
| 128 | 0.0 | 0.022408 | 0.027995 |
| 128 | 0.31 | 0.023147 | 0.029271 |

[Unsmoothed five-height baseline](HYSING-FIVE-HEIGHT-INTERFACE-TRACTION.md) · [Initial traction control](HYSING-CIRCLE-TRACTION-SPREAD.md)

[static](artifacts/leg_hysing/rt0_smoothed_curvature_static.json) · [circle](artifacts/leg_hysing/rt0_smoothed_curvature_circle.json) · [wave](artifacts/leg_hysing/rt0_smoothed_curvature_wave.json) · [history_8](artifacts/leg_hysing/rt0_smoothed_curvature_history_8.json) · [history_16](artifacts/leg_hysing/rt0_smoothed_curvature_history_16.json) · [cli_1](artifacts/leg_hysing/rt0_smoothed_curvature_cli_1.json) · [cli_999](artifacts/leg_hysing/rt0_smoothed_curvature_cli_999.json) · [moving_errors](artifacts/leg_hysing/rt0_smoothed_curvature_moving_errors.json)

```sh
python -m pip install -e '.[dev]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_rt0_interface_jump.py tests/test_hysing_rt0_formulations.py
python scripts/verify_hysing_circle_traction.py --smooth-jump --check-against "$archive/rt0_smoothed_curvature_circle.json"
python scripts/verify_hysing_resting_disc_offsets.py --fourth-order-jump --smooth-jump --check-against "$archive/rt0_smoothed_curvature_static.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --smooth-jump --check-against "$archive/rt0_smoothed_curvature_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --smooth-jump --check-against "$archive/rt0_smoothed_curvature_history_16.json"
python scripts/verify_rt0_wave_traction.py --check-against "$archive/rt0_smoothed_curvature_wave.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --smooth-jump --density-unit 1 > /tmp/smooth-traction-cli-1.json
cmp /tmp/smooth-traction-cli-1.json "$archive/rt0_smoothed_curvature_cli_1.json"
tensorfvm-hysing-rt0 "$archive/hysing_trajectory_reference.json" --case 2 --cpd 8 --end .03 --pressure-refinement 2 --formulation rt0_matched_specific_jump --canonical-material-units --fourth-order-jump --smooth-jump --density-unit 999 > /tmp/smooth-traction-cli-999.json
cmp /tmp/smooth-traction-cli-999.json "$archive/rt0_smoothed_curvature_cli_999.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$archive/rt0_smoothed_curvature_history_8.json" "$archive/rt0_smoothed_curvature_history_16.json" --check-against "$archive/rt0_smoothed_curvature_moving_errors.json"
```
