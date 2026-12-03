# Refine the RT0 pressure grid inside the original PLIC cells

Keep the original liquid fractions, MAC velocity lattice, 10 µs Hysing gravity impulse and finite-box potential. Each parent cell supplies one ELVIRA plane. Subdivide each axis into two and clip the same plane against the four children. Extend the original RT0 velocity linearly onto the refined MAC faces. Solve the [consistent mass projection](HYSING-RT0-PHASE-MASS.md), then average the child normal velocities along each original face and pressure over each original cell. The coarse divergence is the mean of the fine divergences by cancellation of internal fluxes. Only the pressure solve uses the finer lattice. Use `refinement=2` in `project_rt0_velocity`; the default of one uses the parent grid.

## Comparisons on the original velocity readout

The table reports RMS acceleration error in m/s² for Case 2 with one and two pressure subcells per axis. Measure both sets on the original faces against the same independent potential. The last two columns compare the tangential jump on identically sampled faces.

| Parent cells/diameter | Core 1 | Core 2 | Rim 1 | Rim 2 | Jump 1 | Jump 2 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.422468 | 0.159215 | 0.898332 | 0.510623 | 0.385164 | 0.125563 |
| 16 | 0.161337 | 0.0772786 | 0.632955 | 0.373281 | 0.172473 | 0.0587158 |
| 32 | 0.0778543 | 0.0365127 | 0.452738 | 0.27594 | 0.144821 | 0.0383907 |
| 64 | 0.0363728 | 0.0176951 | 0.316442 | 0.191401 | 0.133285 | 0.0261268 |

Independently subdivide the two layered grids, integrate the basis products by phase-wise Gauss quadrature, solve a mixed saddle-point system and average its faces and pressures back to the parent grid. Across twelve layered controls the largest parent face-velocity discrepancy is 7.79×10⁻¹² m/s and the pressure discrepancy is below 3.89×10⁻⁸ Pa. Both material orderings give zero hydrostatic velocity and a maximum cell-average pressure difference below 6.54×10⁻¹³ Pa. The energy identity holds in the fine velocity space; parent averaging discards the resolved subcell variation. A full moving-interface trajectory requires its own speed, shape and units verification.

[Layered mixed-system control](artifacts/leg_hysing/rt0_layered_subcells2.json) · [Circular impulses on four parent grids](artifacts/leg_hysing/rt0_circle_subcells2.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_rt0_pressure.py
python scripts/verify_rt0_layered_pressure.py --refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_layered_subcells2.json
python scripts/verify_hysing_disk_transmission.py --rt0 --refinement 2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_circle_subcells2.json
```
