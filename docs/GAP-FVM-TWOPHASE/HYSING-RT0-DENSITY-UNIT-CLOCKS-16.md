# Hysing Case 2 density-unit and adaptive-step regression

Run the sealed 1 × 2 m tank for 3 s from a gas disc of radius 0.25 m centred at (0.5, 0.5) m. Use 16 cells per initial bubble diameter, PLIC transport, conservative viscous stress, harmonic vertex viscosity and height-parabola curvature. Densities are 1000 and 1 kg/m³, viscosities 10 and 0.1 Pa s, surface tension 1.96 N/m and gravity 0.98 m/s². Keep length and velocity units fixed. Divide densities, viscosities and surface tension by the chosen density unit. Restore physical pressure before measuring its error. All archived measurements were repeated from initial conditions.

## Shared accepted steps

Assemble mass, viscosity and face tension per liquid density. Compare ordinary (0) and relative material momentum transport (1). Each pair advances on a shared accepted step. Errors are maxima over all accepted steps. Identically represented material ratios can produce identical velocity and interface fields. Nearby unit conversions can round these ratios differently.

| Density unit (kg/m³) | Relative transport | Fraction | Speed (m/s) | Pressure (Pa) | Unit checks passed |
|---:|---:|---:|---:|---:|---|
| 1000 | 0 | 1.89372e-05 | 0.000508788 | 0.0351017 | False |
| 1000 | 1 | 0 | 0 | 0 | True |
| 997 | 0 | 2.95651e-05 | 0.000538345 | 0.0415811 | False |
| 997 | 1 | 0 | 0 | 1.13687e-13 | True |
| 999 | 0 | 5.49856e-05 | 0.000528389 | 0.0303707 | False |
| 999 | 1 | 5.10222e-05 | 0.000594645 | 0.0512646 | False |

## Independently selected steps

Run both systems on separate clocks. Clip the last step to land on 3 s. The clock variant evaluates the same stability limits with phase coefficients per liquid density. The skew compares times at matching step indices. Field errors compare the final physical endpoint.

| Model | Unit | SI steps | Converted steps | Peak clock skew (s) | Fraction | Speed (m/s) | Pressure (Pa) |
|---|---:|---:|---:|---:|---:|---:|---:|
| rt0_specific_stokes | 1000 | 2996 | 2996 | 3.43129e-08 | 2.53027e-05 | 0.000450986 | 0.00891893 |
| rt0_specific_clock | 1000 | 2996 | 2996 | 0 | 0 | 0 | 0 |
| rt0_specific_clock | 997 | 2996 | 2996 | 0 | 0 | 0 | 1.13687e-13 |
| rt0_specific_clock | 999 | 2996 | 2996 | 1.03015e-07 | 5.87414e-05 | 0.000247013 | 0.00586704 |

## Independent physical references

Signed endpoint errors below are SI minus each group for the shared-step, relative-transport, density-unit-1000 run. The coarse interface perimeter limits the circularity estimate.

| Group | Rise speed (m/s) | Centre height (m) | Circularity |
|---|---:|---:|---:|
| TP2D | 0.00042702 | 0.00997506 | 0.176365 |
| FreeLIFE | 0.0118864 | 0.0230814 | 0.426278 |
| MooNMD | 0.00406956 | 0.0103054 | 0.376616 |

[Shared-step histories and reference file hashes](artifacts/leg_hysing/rt0_specific_shared_steps_16.json) · [Independent clocks](artifacts/leg_hysing/rt0_specific_independent_steps_16.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_moving_pressure.py ff-angular/src/assets/files/bubble2 --cells 16 --duration 3 --model rt0_specific_stokes --relative-momentum --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_shared_steps_16.json
python scripts/verify_rt0_independent_clocks.py --cells 16 --duration 3 --density-unit 1000 --model rt0_specific_clock --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_independent_steps_16.json
```

## Physical trajectory on the normalized clock

Compare the 0.01–3 s rise-speed RMS and the symmetric difference of the two skirt regions at 3 s.

| Group | Speed RMS (mm/s) | Skirt area difference (cm²) |
|---|---:|---:|
| TP2D | 4.5414 | 32.6328 |
| FreeLIFE | 6.4249 | 81.5780 |
| MooNMD | 4.7094 | 63.2806 |

[Full trajectory](artifacts/leg_hysing/rt0_specific_clock_history_16.json)

```bash
python scripts/verify_hysing_bounded_shape.py ff-angular/src/assets/files/bubble2 --model rt0_specific_clock --relative-momentum --cells 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_16.json
```

## Matched single-coefficient perturbations

On the 8-cell/diameter grid, hold the density unit at 1000 kg/m³. Lower each specified coefficient to its next representable float toward zero. Use shared accepted steps. Compare full three-second peak differences. These tests measure sensitivity to rounded inputs without changing the units.

| Coefficients changed | Fraction | Velocity (m/s) | Pressure (Pa) |
|---|---:|---:|---:|
| rho_gas | 6.80148e-09 | 6.14656e-08 | 3.98828e-05 |
| mu_gas | 2.19525e-08 | 6.71981e-08 | 3.99905e-05 |
| mu_liquid | 1.80921e-08 | 5.5693e-08 | 3.99703e-05 |
| sigma | 3.97047e-09 | 1.19575e-08 | 4.73193e-06 |
| all | 1.30639e-08 | 7.24208e-08 | 3.99381e-05 |

[Stored coefficient bits and replays](artifacts/leg_hysing/rt0_one_ulp_material_sensitivity.json)

```bash
for k in rho_gas mu_gas mu_liquid sigma all; do python scripts/verify_hysing_material_sensitivity.py --changed "$k" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_one_ulp_material_sensitivity.json || exit 1; done
```

## Full independent-clock differences at density unit 999 kg/m³

Compare piecewise linear reconstructions of each stored field on the union of both sets of time knots. Each component difference is linear between successive union knots, so its maximum absolute value occurs at a knot. The separate endpoint-only experiment gives identical final errors.

| Cells/diameter | Noninitial union knots | Peak fraction | Peak velocity (m/s) | Peak pressure (Pa) |
|---:|---:|---:|---:|---:|
| 8 | 1501 | 5.39927e-09 | 1.09521e-07 | 4.6095e-06 |
| 16 | 5829 | 7.51922e-05 | 0.000605627 | 0.0469709 |

[Peak times and endpoint measurements](artifacts/leg_hysing/rt0_density_999_union_clocks.json)

```bash
for n in 8 16; do python scripts/verify_hysing_independent_histories.py --cells "$n" --density-unit 999 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_density_999_union_clocks.json || exit 1; done
```
