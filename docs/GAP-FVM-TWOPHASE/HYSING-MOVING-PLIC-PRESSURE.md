# Pressure transmission on the moving Hysing Case 2 interface

Use a 1 × 2 m sealed tank with Hysing Case 2 materials, an exact 0.5 m diameter disk, phase-first PLIC transport, material momentum, conservative viscous stress, harmonic shear viscosity and height-parabola curvature. Advance from rest separately to 0.02 s and 0.5 s on 16 × 32 and 32 × 64 cells. For each window and model, evolve two copies with base densities of 1 and 1000 kg/m³ and the same length and time units. The existing step-size, pressure, velocity, volume and fraction checks apply. Each of the twelve paired runs was repeated from rest.

The arithmetic control uses the standard incremental pressure step. The benchmark-only PLIC variants omit old pressure from the explicit predictor and solve for total pressure on the newly advected liquid fractions. The normalized variant divides both densities by liquid density for the global pressure solve and restores its pressure units afterward. Both retain the original capillary acceleration. These short-window tests do not validate the three-second skirt or long-time stability.

## Half-second results

The last three columns give SI rise speed minus the independent reference in mm/s at 0.5 s, using linear interpolation on each group's own time series. The archive also includes centroid and circularity, source digests, the first field threshold crossings and every peak conversion discrepancy.

| Cells/diameter | Pressure model | Unit gate | Peak fraction difference | TP2D | FreeLIFE | MooNMD |
|---:|---|---|---:|---:|---:|---:|
| 8 | arithmetic | True | 2.1982e-14 | +2.0489 | +2.8468 | +3.7801 |
| 8 | plic | True | 2.1673e-11 | -9.8835 | -9.0856 | -8.1523 |
| 8 | plic_normalized | True | 4.3332e-11 | -9.8835 | -9.0856 | -8.1523 |
| 16 | arithmetic | True | 6.6556e-09 | +2.8268 | +3.6247 | +4.5580 |
| 16 | plic | False | 6.363e-08 | -5.9641 | -5.1662 | -4.2328 |
| 16 | plic_normalized | False | 4.0996e-08 | -5.9641 | -5.1662 | -4.2328 |

Follow the [FEATFLOW reference setup](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md) for the published histories. Use Bash from the TensorFVM root. The reference groups report numerical simulations. The unit gate checks whether the same physical trajectory survives a change of measurement units.

[Paired trajectories and reference offsets](artifacts/leg_hysing/moving_plic_pressure_windows.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_moving_pressure.py tests/test_hysing_unit_scales.py tests/test_plic_pressure.py
for n in 8 16; do for t in 0.02 0.5; do for m in arithmetic plic plic_normalized; do python scripts/verify_hysing_moving_pressure.py reference-ff/src/assets/files/bubble2 --cells "$n" --duration "$t" --model "$m" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/moving_plic_pressure_windows.json >/dev/null || exit 1; done; done; done
```
