# The 24-cell Case 2 conversion discrepancy at three physical endpoints

Run the same Case 2 material coefficients, gravity and initial condition separately in SI and computational units (length 0.5 m, velocity 0.7 m/s, density 1000 kg/m³, pressure 490 Pa). Both trajectories choose their own stable time steps. Restart each endpoint from rest and repeat the entire pair independently; each output reproduced byte for byte. Exact covariance under a unit change predicts zero difference at the same physical endpoint. See the [startup gauge control](HYSING-CASE2-PRESSURE-GAUGE-STARTUP-24.md) for manufactured tests and [external speed and shape errors](HYSING-CASE2-TRANSPORT-24.md) for physical validation.

The 3 s endpoint reproduces a raw pressure difference of 19.782059 Pa, a velocity component difference of 0.0122912 m/s and a liquid-fraction difference of 0.00601863. Both runs accept 6697 steps, with a maximum equal-index clock skew of 2.70 µs. Equal counts therefore do not guarantee an equal state. Compare these separate endpoint solves without inferring a time of first divergence between 1 and 3 s. The 3 s end pressure gradient and gauge offset are measured in a separate replay.

| End (s) | SI / converted steps | Max clock skew (s) | Fraction max | Velocity max (m/s) | Raw pressure max (Pa) | Centered pressure max (Pa) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 538 / 538 | 3.802514e-15 | 2.656091e-09 | 7.419561e-09 | 7.449504e-07 | 7.449505e-07 |
| 1.00 | 2212 / 2212 | 1.438104e-10 | 1.46539e-09 | 9.545174e-09 | 2.23648e-07 | 2.236481e-07 |
| 3.00 | 6697 / 6697 | 2.695599e-06 | 0.006018627 | 0.01229122 | 19.78206 | — |

[Full run records](artifacts/leg_hysing/case2_unit_endpoint_growth_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 0.25 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_endpoint_growth_24.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 1.0 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_endpoint_growth_24.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3.0 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_endpoint_growth_24.json
```
