# Hysing Case 2 density-unit and adaptive-step regression

Run the sealed 1 × 2 m tank for 3 s from a gas disc of radius 0.25 m centred at (0.5, 0.5) m. Use 8 cells per initial bubble diameter, PLIC transport, conservative viscous stress, harmonic vertex viscosity and height-parabola curvature. Densities are 1000 and 1 kg/m³, viscosities 10 and 0.1 Pa s, surface tension 1.96 N/m and gravity 0.98 m/s². Keep length and velocity units fixed. Divide densities, viscosities and surface tension by the chosen density unit. Restore physical pressure before measuring its error. All archived measurements were repeated from initial conditions.

## Shared accepted steps

Assemble mass, viscosity and face tension per liquid density. Compare ordinary (0) and relative material momentum transport (1). Each pair advances on a shared accepted step. Errors are maxima over all accepted steps. Identically represented material ratios can produce identical velocity and interface fields. Nearby unit conversions can round these ratios differently.

| Density unit (kg/m³) | Relative transport | Fraction | Speed (m/s) | Pressure (Pa) | Unit checks passed |
|---:|---:|---:|---:|---:|---|
| 1000 | 0 | 1.98437e-08 | 5.93946e-08 | 4.00047e-05 | False |
| 1000 | 1 | 0 | 0 | 0 | True |
| 997 | 0 | 1.09299e-08 | 6.32868e-08 | 2.56494e-05 | False |
| 997 | 1 | 0 | 0 | 1.13687e-13 | True |
| 999 | 0 | 2.11017e-08 | 6.07776e-08 | 4.00095e-05 | False |
| 999 | 1 | 1.66877e-08 | 8.04912e-08 | 3.99554e-05 | False |

## Independently selected steps

Run both systems on separate clocks. Clip the last step to land on 3 s. The clock variant evaluates the same stability limits with phase coefficients per liquid density. The skew compares times at matching step indices. Field errors compare the final physical endpoint.

| Model | Unit | SI steps | Converted steps | Peak clock skew (s) | Fraction | Speed (m/s) | Pressure (Pa) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rt0_specific_stokes | 1000 | 766 | 766 | 4.26961e-10 | 1.53321e-08 | 5.05703e-09 | 1.79226e-06 |
| rt0_specific_clock | 1000 | 766 | 766 | 0 | 0 | 0 | 0 |
| rt0_specific_clock | 997 | 766 | 766 | 0 | 0 | 0 | 1.13687e-13 |
| rt0_specific_clock | 999 | 766 | 766 | 2.14779e-11 | 3.09143e-09 | 1.63275e-09 | 4.53585e-07 |

## Independent physical references

Signed endpoint errors below are SI minus each group for the shared-step, relative-transport, density-unit-1000 run. The coarse interface perimeter limits the circularity estimate.

| Group | Rise speed (m/s) | Centre height (m) | Circularity |
|---|---:|---:|---:|
| TP2D | -0.0115641 | 0.00193852 | 0.309958 |
| FreeLIFE | -0.000104719 | 0.0150449 | 0.559871 |
| MooNMD | -0.00792153 | 0.0022689 | 0.510209 |

[Shared-step histories and reference file hashes](artifacts/leg_hysing/rt0_specific_shared_steps.json) · [Independent clocks](artifacts/leg_hysing/rt0_specific_independent_steps.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_moving_pressure.py ff-angular/src/assets/files/bubble2 --cells 8 --duration 3 --model rt0_specific_stokes --relative-momentum --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_shared_steps.json
python scripts/verify_rt0_independent_clocks.py --cells 8 --duration 3 --density-unit 1000 --model rt0_specific_clock --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_independent_steps.json
```

## Physical trajectory on the normalized clock

Compare the 0.01–3 s rise-speed RMS and the symmetric difference of the two skirt regions at 3 s.

| Group | Speed RMS (mm/s) | Skirt area difference (cm²) |
|---|---:|---:|
| TP2D | 15.9404 | 164.0845 |
| FreeLIFE | 12.8833 | 175.5476 |
| MooNMD | 14.5327 | 179.2608 |

[Full trajectory](artifacts/leg_hysing/rt0_specific_clock_history_8.json)

```bash
python scripts/verify_hysing_bounded_shape.py ff-angular/src/assets/files/bubble2 --model rt0_specific_clock --relative-momentum --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_8.json
```
