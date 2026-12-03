# Local one-step unit defects along the native Hysing trajectory

Use the full sealed Hysing Case 2 tank, exact initial disk, material momentum, conservative viscosity, harmonic vertex viscosity, height-parabola curvature, and a one-cell parallel pressure strip. Only the density base changes. The independent step starts from native SI phase fraction and velocities and the native pressure divided by the selected density base. Rebuild the material coefficients and advance the converted and native systems by one native stable step. Both keep the same PLIC sweep order and cold-start the pressure correction. Repeat along the native SI path.

The exact unit transformation predicts zero restored field difference. For each operator, take the absolute maximum over grid locations and accepted times. The freely evolving comparator accumulates its own previous errors. Its time-step history can diverge from the local control once the stable-step estimates separate.

| Cells/diameter | Duration (s) | Density unit (kg/m³) | Local steps | Local transport increment (m/s) | Local predictor (m/s) | Local corrected velocity (m/s) | Freely evolving velocity (m/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.5 | 1024 | 123 | 0 | 0 | 0 | 0 |
| 8 | 0.5 | 1000 | 123 | 2.22e-16 | 4.02e-15 | 6.33e-12 | 7.083e-05 |
| 8 | 0.5 | 1024.0000000000002 | 123 | 2.22e-16 | 3.525e-15 | 2.187e-12 | 0.0359 |
| 8 | 3 | 1000 | 813 | 6.661e-16 | 4.02e-15 | 1.304e-11 | 0.07975 |
| 16 | 3 | 1000 | 3118 | 1.872e-13 | 1.872e-13 | 4.691e-12 | 2.049 |

The one-step phase field is identical at every sampled step: both calculations advect it from the same starting velocity before predicting the new velocity. The full trajectory can accumulate an earlier corrected-velocity difference in its next phase sweep. Each JSON also records the maximum face-density, pressure and pressure-correction discrepancies and the step of each maximum. The local diagnostic permits inference about amplification along this trajectory without identifying one operator as the sole cause.

[Density-neighbour reference](HYSING-DENSITY-NEIGHBORS.md) · [Physical case specification](https://doi.org/10.1002/fld.1934)

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_single_step_units.py --cpd 8 --duration .5 --density 1024 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/local_step_8_p5_1024.json
python scripts/verify_hysing_single_step_units.py --cpd 8 --duration .5 --density 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/local_step_8_p5_1000.json
python scripts/verify_hysing_single_step_units.py --cpd 8 --duration .5 --density 1024.0000000000002 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/local_step_8_p5_1024p0000000000002.json
python scripts/verify_hysing_single_step_units.py --cpd 8 --duration 3 --density 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/local_step_8_3_1000.json
python scripts/verify_hysing_single_step_units.py --cpd 16 --duration 3 --density 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/local_step_16_3_1000.json
```
