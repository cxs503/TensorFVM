# Interfacial pressure work on an RT0 velocity field

Prescribe liquid-minus-gas pressure in Pa on all parent vertices with `interface_pressure_jump` in `project_rt0_velocity`. Linearly interpolate along edges and bilinearly inside each cell. The force is q ∇α, where α is the liquid indicator. On a sealed grid the outer normal velocity vanishes and the work equals −∫α div(q w) dA for any admissible RT0 face field w. Evaluating this integral takes the liquid area, its two first moments and its centred xy moment. Internal edge contributions from neighbouring PLIC reconstructions are included. Refined pressure grids sample the same parent pressure field.

## Independent oblique work and constant jump

Cut an 11 × 9 grid of 0.1 m squares with y = 0.163 + 0.46x m. Set independent seeded vertex pressures and admissible MAC velocities. Clip the line to each square and use two-point Gauss quadrature directly on the segment. The weak and direct work rates per metre of span are both 0.01073326468 W/m and differ by 1.08 × 10⁻¹⁶ W/m. On a separate 16 × 16 grid of arbitrary cell fractions, a constant 7.84 Pa jump has exact zero velocity and mean-free pressure 7.84(α − mean α) Pa. Across the parent and 2 × 2 subcell runs the pressure error is below 8.0 × 10⁻¹⁵ Pa and speed below 2.0 × 10⁻¹⁸ m/s.

## Linear finite-depth interfacial restoring acceleration

Start both inviscid layers at rest in a sealed 0.1 m square. The liquid depth is 0.0375 m and the gas depth 0.0625 m. Set liquid density to 1000 kg/m³ and surface tension to 1.96 N/m. With k = 2π/0.1 m⁻¹ and small amplitude A = 10⁻⁵ m, prescribe q = σk²A cos(kx) at the flat reference interface. Potential flow with rigid lids gives ω² = σk³ / [ρₗ coth(khₗ) + ρg coth(khg)]. The linearized interface acceleration is −Aω² cos(kx). Project the measured normal acceleration onto the exact face averages of the cosine. This checks the initial restoring acceleration with supplied curvature. Evolved curvature and nonlinear bubble shape require separate trajectories.

| Liquid/gas density ratio | Pressure subcells per axis | 16 cells, error (%) | 32 cells, error (%) | 64 cells, error (%) |
|---:|---:|---:|---:|---:|
| 2 | 1 | 1.21964 | 0.30302 | 0.07564 |
| 2 | 2 | 1.37732 | 0.33086 | 0.08095 |
| 1000 | 1 | 1.18717 | 0.29477 | 0.07357 |
| 1000 | 2 | 1.36982 | 0.32888 | 0.08044 |

[Pressures, work rates and acceleration errors](artifacts/leg_hysing/rt0_interface_jump.json) · [Finite-depth reference and physical assumptions](CAPILLARY-WAVE-SIGNAL.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_rt0_interface_jump.py
python scripts/verify_rt0_interface_jump.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_interface_jump.json
```
