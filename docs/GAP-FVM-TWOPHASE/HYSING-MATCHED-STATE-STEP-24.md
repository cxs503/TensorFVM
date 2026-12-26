# Matched-state single-step comparison in three unit systems

Start the canonical-material RT0 Case 2 solver at rest with either a uniform liquid field, uniform gas, or one of the archived terminal gas shapes. Hold incoming velocity and pressure at zero in all systems. Use the 24-cell-per-diameter grid and resolved-donor curvature with Youngs transport for every step; Youngs and ELVIRA in the table identify the provenance of the two shapes. Take a single physical step of 0.1 ms and restore SI units. Compare SI against base (length, speed, density) values (0.5,0.7,1000) and (0.37,0.43,823). Dimensionally equivalent calculations predict zero field difference. In each single-phase control the analytical vertical pressure gradient is −ρg with zero horizontal gradient and velocity. The largest hydrostatic slope error across units and directions is 9.10e−12 Pa/m.

The two nonuniform geometries have centered pressure differences below 9e−13 Pa across all four trials. Resetting the flow field tests a common single-step input. To reproduce the drift in the fully evolved flow, retain its velocity, phase distribution and clock history. [Three-second endpoint difference](HYSING-CASE2-UNIT-ENDPOINT-GROWTH-24.md) · [Frozen capillary operator](HYSING-FROZEN-CAPILLARY-WORK-UNITS.md)

| Shape | Length unit (m) | Raw pressure difference (Pa) | Centered pressure difference (Pa) | Velocity difference (m/s) | Fraction difference |
|---|---:|---:|---:|---:|---:|
| liquid | 0.50 | 4.4338e-12 | 4.536e-12 | 0 | 0 |
| liquid | 0.37 | 4.3201e-12 | 4.3462e-12 | 0 | 0 |
| gas | 0.50 | 4.6629e-15 | 4.8526e-15 | 0 | 0 |
| gas | 0.37 | 1.7764e-15 | 1.8996e-15 | 0 | 0 |
| youngs | 0.50 | 5.6843e-13 | 6.2119e-13 | 2.2091e-17 | 0 |
| youngs | 0.37 | 7.1054e-13 | 6.2487e-13 | 2.6888e-17 | 0 |
| elvira | 0.50 | 1.0232e-12 | 8.53e-13 | 9.4597e-18 | 0 |
| elvira | 0.37 | 1.0232e-12 | 8.5276e-13 | 7.4742e-18 | 0 |

[Full pressure, velocity and hydrostatic checks](artifacts/leg_hysing/case2_matched_state_step_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_matched_state_step.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_matched_state_step_24.json
```
