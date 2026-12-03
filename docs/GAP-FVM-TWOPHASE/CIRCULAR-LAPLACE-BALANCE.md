# Balancing a prescribed circular surface-tension jump

For a fixed 2D circular gas cavity, a constant surface tension σ produces the Young–Laplace jump p_inside − p_outside = σ/R. Pass `surface_tension` to `solve_circular_pressure` or `project_circular_velocity`. Subtract the piecewise constant jump from the physical rim-pressure data before solving for the continuous pressure; evaluate accelerations from the continuous part and restore the jump in the reported physical pressure. A sealed solve sets the mean of the total physical pressure to zero. This case supplies the interface radius and assumes uniform surface tension.

Run the initial Hysing tank on four resolutions, both at rest and under the 10 μs gravity impulse. Compare tension on/off for identical material densities, velocities and walls. The velocity response to the constant jump should vanish. Measure the pressure change on both sides and check its zero-mean field against the independent cylindrical Laplace law. Repeat in a density unit of 1000 kg/m³.

| Case | Gravity (m/s²) | Expected jump (Pa) | Maximum jump error over four grids (Pa) | Maximum velocity change (m/s) |
|---:|---:|---:|---:|---:|
| 1 | 0 | 98 | 0 | 0 |
| 1 | 0.98 | 98 | 0 | 0 |
| 2 | 0 | 7.84 | 2.6645e-15 | 0 |
| 2 | 0.98 | 7.84 | 2.5757e-14 | 0 |

A separate prescribed-pressure test places the circle through the outer pressure ring, so 11 left boundary samples include the gas jump. Both phases carry a radial quadratic pressure with continuous normal acceleration. The maximum physical pressure and face acceleration errors are 2.9389e-12 Pa and 2.6557e-12 m/s². Curvature from a moving volume fraction field requires a separate test.

[Raw balance and radial control](artifacts/leg_hysing/circular_laplace_balance.json) · [Gravity-only curved-interface projection](HYSING-CIRCULAR-PRESSURE-TRANSMISSION.md)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_circular_pressure.py
python scripts/verify_circular_laplace_balance.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/circular_laplace_balance.json
```
