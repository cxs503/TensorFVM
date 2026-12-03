# Which velocity does a pressure impulse produce on a mixed face?

Consider inviscid parallel layers initially at rest. The liquid area fraction is f, with the interface parallel to the imposed pressure gradient. Integrate the negative tangential pressure gradient over 0.125 s to give J = ±1 Pa·s/m. The exact liquid and gas increments are J/ρₗ and J/ρg. At an interior MAC face, apply this linear pressure field with TensorFVM's velocity correction. This manufactured local test prescribes pressure directly. No tank trajectory or wall pressure solve is involved.

The volume velocity Uᵥ is f J/ρₗ + (1−f) J/ρg. With mean density B = fρₗ + (1−f)ρg, the mass velocity Uₘ is J/B. Pressure supplies momentum density J. For gas mass fraction w = (1−f)ρg/B and phase slip s = J/ρg − J/ρₗ, the two means obey Uₘ = Uᵥ + [w−(1−f)]s. Conversion here uses the independent analytic slip.

| Densities (kg/m³) | f | J (Pa·s/m) | Arithmetic face, Uₘ (m/s) | Parallel face, Uᵥ (m/s) | Momentum density if Uᵥ is used as Uₘ (kg/m²/s) | After conversion |
|---|---:|---:|---:|---:|---:|---:|
| 1000, 100 | 0.5 | 1 | 0.00181818 | 0.005500 | 3.025 | 1 |
| 1000, 1 | 0.5 | 1 | 0.00199800 | 0.500500 | 250.50025 | 1 |

Recompute 80 combinations of material case, direction, sign, fraction and pressure rule. Include the pure layers where the two means coincide. Compare native velocities with rational predictions and verify the recovered momentum for every row. The distinction matters when a volume-flux velocity is passed to a mass-weighted reconstruction. Extending this conversion to a rising bubble requires a model for the phase slip on changing oblique interfaces.

[Numerical values](artifacts/leg_hysing/stratified_pressure_velocity.json) · [Geometry of parallel pressure paths](HYSING-PARALLEL-PRESSURE-PATHS.md)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_stratified_pressure_velocity.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/stratified_pressure_velocity.json
```
