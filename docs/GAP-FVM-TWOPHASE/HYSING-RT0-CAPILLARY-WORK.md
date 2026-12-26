# Capillary work in the consistent RT0 pressure projection

Use the original 0.25 m radius circle in the sealed Hysing tank. Start at rest with zero gravity, use a 0.1 ms impulse and keep both published material pairs. The exact 2D Young–Laplace pressure excess inside the gas is σ/R, giving 98 Pa for Case 1 and 7.84 Pa for Case 2. The reference cell pressure is that excess times the gas fraction, with the cell mean subtracted. Use both exact curvature and height-parabola curvature estimated from the same exact initial cell fractions.

The optional `face_force_density` argument of `project_rt0_velocity` supplies the two interior MAC force arrays in N/m³. Pair their work with face velocity directly in the discrete momentum equation. With r pressure subdivisions per axis, lift the load by the transpose of the face-average restriction. Each fine face on a parent interior face receives r times the coarse force density, since the fine area is 1/r² of the parent area and its velocity contributes 1/r of the parent mean. Other fine faces receive zero from this load. A parent pressure gradient then lifts to the gradient of a cellwise-constant prolongation of that pressure. A separate non-gradient test forms the restriction matrix explicitly and compares projected velocity and pressure with a phase-wise Gauss-integrated mixed solve.

## Case 2 at 32 cells per diameter

The velocity-kick control first divides the face force by the arithmetic face density before applying the consistent RT0 projection. Both routes use the same capillary force, time step and pressure resolution. Measure peak parasitic face speed, mean pure-phase pressure jump and the RMS error of all cell pressures.

| Curvature | Subcells/axis | Force application | Peak speed (m/s) | Jump (Pa) | Pressure RMS (Pa) |
|---|---:|---|---:|---:|---:|
| exact | 1 | velocity_kick | 6.28997e-05 | 7.12253 | 0.291217 |
| exact | 1 | face_work | 5.05015e-20 | 7.84 | 6.21026e-16 |
| exact | 2 | velocity_kick | 3.86002e-05 | 7.09477 | 0.308274 |
| exact | 2 | face_work | 1.51821e-18 | 7.84 | 6.02911e-16 |
| height_parabola | 1 | velocity_kick | 6.29923e-05 | 7.13712 | 0.288663 |
| height_parabola | 1 | face_work | 3.01387e-06 | 7.85606 | 0.00481023 |
| height_parabola | 2 | velocity_kick | 3.8664e-05 | 7.10929 | 0.305828 |
| height_parabola | 2 | face_work | 9.31711e-06 | 7.85605 | 0.0048036 |

Across both materials, three parent meshes and both pressure grids, known-curvature face work has maximum speed 1.518e-18 m/s and maximum pressure RMS error 9.472e-15 Pa. Estimated curvature leaves a measurable pressure error and parasitic velocity. These are static impulse comparisons. Complete moving-interface speed, skirt and unit sensitivity require separate trajectories.

[48 capillary work comparisons](artifacts/leg_hysing/rt0_capillary_work.json) · [RT0 grid and energy definition](HYSING-RT0-PHASE-MASS.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_rt0_pressure.py
python scripts/verify_rt0_capillary_work.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_capillary_work.json
```
