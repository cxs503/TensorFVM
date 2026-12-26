# Coupled RT0 response of a two-layer viscous wave

Place the Hysing Case 2 liquid above the gas in a sealed 1 m square, with both layers initially 0.5 m deep, no-slip lids and slip sidewalls. Give the stationary interface a cosine displacement of steepness 0.04. Mode 6 grows and mode 8 restores. Use the same split phase/mass transport, five-column curvature and right-angle wall extension for both RT0 stress closures. Limit each timestep to 1 ms and sample at four physical times up to 0.15 s. Each history is reproduced twice.

The independent reference solves linear, unsteady, finite-depth two-fluid Stokes flow in the Laplace domain. Match tangential velocity, tangential stress, kinematic motion and normal traction at the interface, then invert the response. The archived 16-, 24- and 32-term inversion and its analytical checks are in [the wave benchmark](HYSING-VISCOUS-MODES.md). At fixed nonzero steepness the difference from linear theory includes finite-amplitude effects. This tank isolates interface response and has a different initial condition from the rising bubble.

| Cells across tank | Stress | Mode | Reference ratio at 0.15 s | Computed | Signed error | Peak sampled area drift (m²) |
|---:|---|---:|---:|---:|---:|---:|
| 32 | baseline | 6 | 1.038331 | 1.041487 | +0.003156 | 4.44e-16 |
| 32 | baseline | 8 | 0.963515 | 0.952913 | -0.010602 | 4.44e-16 |
| 32 | planar | 6 | 1.038331 | 1.038824 | +0.000493 | 4.44e-16 |
| 32 | planar | 8 | 0.963515 | 0.957201 | -0.006314 | 4.44e-16 |
| 64 | baseline | 6 | 1.038331 | 1.040265 | +0.001934 | 8.88e-16 |
| 64 | baseline | 8 | 0.963515 | 0.959089 | -0.004426 | 8.88e-16 |
| 64 | planar | 6 | 1.038331 | 1.038694 | +0.000363 | 8.88e-16 |
| 64 | planar | 8 | 0.963515 | 0.961527 | -0.001988 | 9.99e-16 |

[rt0_viscous_modes_32_baseline](artifacts/leg_hysing/rt0_viscous_modes_32_baseline.json) · [rt0_viscous_modes_32_planar](artifacts/leg_hysing/rt0_viscous_modes_32_planar.json) · [rt0_viscous_modes_64_baseline](artifacts/leg_hysing/rt0_viscous_modes_64_baseline.json) · [rt0_viscous_modes_64_planar](artifacts/leg_hysing/rt0_viscous_modes_64_planar.json)

```bash
python -m pip install -e '.[dev,amg]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_interfacial_mode_history.py --viscous --rt0-stress baseline --right-angle-sidewalls --cells 32 --modes 6 8 --curvature height_fourth > /tmp/wave-32-baseline.json
cmp /tmp/wave-32-baseline.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_viscous_modes_32_baseline.json
python scripts/verify_interfacial_mode_history.py --viscous --rt0-stress planar --right-angle-sidewalls --cells 32 --modes 6 8 --curvature height_fourth > /tmp/wave-32-planar.json
cmp /tmp/wave-32-planar.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_viscous_modes_32_planar.json
python scripts/verify_interfacial_mode_history.py --viscous --rt0-stress baseline --right-angle-sidewalls --cells 64 --modes 6 8 --curvature height_fourth > /tmp/wave-64-baseline.json
cmp /tmp/wave-64-baseline.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_viscous_modes_64_baseline.json
python scripts/verify_interfacial_mode_history.py --viscous --rt0-stress planar --right-angle-sidewalls --cells 64 --modes 6 8 --curvature height_fourth > /tmp/wave-64-planar.json
cmp /tmp/wave-64-planar.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_viscous_modes_64_planar.json
```
