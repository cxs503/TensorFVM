# Density-unit neighbours in the evolving Hysing bubble

Use the full sealed Hysing Case 2 tank with 8 cells across the diameter. Keep the initial exact disk, material momentum, conservative stress, harmonic vertex viscosity, height-parabola curvature and a one-cell parallel pressure strip. Integrate SI and each converted run independently with a common stable step to 0.5 s. Only the mass-density unit changes. Hysing et al. supply the physical inputs ([Table I](https://doi.org/10.1002/fld.1934)).

The reference for restored fields is the native SI integration. As a separate arithmetic check, compute each stored material coefficient divided by the selected base in binary64, then multiply it back with exact rational arithmetic and compare to the original binary64 coefficient. The coefficient check covers both densities, both viscosities and surface tension. Each field error is the maximum over all accepted steps and grid locations.

| Density unit (kg/m³) | Largest relative input discrepancy | Liquid fraction | Velocity (m/s) | Pressure (Pa) |
|---|---:|---:|---:|---:|
| nextDown(1024) | 1.110e-16 | 7.225e-06 | 8.080e-05 | 1.399e-02 |
| 1024 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| nextUp(1024) | 5.551e-17 | 2.876e-03 | 3.590e-02 | 1.088e+00 |
| 1000 | 2.082e-17 | 6.332e-06 | 7.083e-05 | 1.226e-02 |

The two adjacent base values differ from 1024 by one representable step in either direction. The physical density ratio stays 1000:1 in all four experiments. The 1024 control tests an exact exponent shift. A change in the restored trajectory can include rounding throughout the nonlinear integration as well as initial coefficient conversion. This half-second comparison measures sensitivity on one grid.

[Full measurements](artifacts/leg_hysing/case2_density_neighbors.json) · [Three-second unit benchmarks](HYSING-CONVENTIONAL-UNIT-COMPONENTS.md)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_density_neighbors.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_density_neighbors.json
```
