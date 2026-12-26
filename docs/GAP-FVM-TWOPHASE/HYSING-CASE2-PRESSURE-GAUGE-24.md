# Pressure offsets and gradient discrepancies under a change of units

Use Hysing Case 2 at 24 cells per bubble diameter in a 1 × 2 m tank: liquid/gas densities 1000/1 kg/m³, viscosities 10/0.1 Pa·s, gravity 0.98 m/s² and tension 1.96 N/m. Advance SI and scaled systems independently to each common endpoint. The scaled length, velocity and density units are 0.5 m, 0.7 m/s and 1000 kg/m³; one computational pressure unit is 490 Pa. Subtract the pressure fields after restoring SI. On this uniform grid the volume-weighted gauge shift is the arithmetic mean of their difference. The raw mean square equals the squared gauge shift plus the centered mean square. Adjacent cell differences remove every constant gauge offset. Divide their maximum by the cell spacing (0.5/24 m) to recover the maximum component of the pressure gradient difference.

Exact unit covariance gives zero for every discrepancy. The manufactured tilted pressure with two constant offsets independently tests signs and scales. Each endpoint was computed twice starting from rest; the final raw three-second result also agrees with a separate run without the gauge diagnostics. Compare physical trajectory errors separately against [three independent groups](HYSING-CASE2-TRANSPORT-24.md).

| End (s) | Raw max (Pa) | Signed offset (Pa) | Centered RMS (Pa) | Centered max (Pa) | Max face jump (Pa) | Max gradient component (Pa/m) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 7.449504e-07 | 5.8453462e-14 | 1.789621e-08 | 7.4495046e-07 | 1.1814603e-06 | 5.6710093e-05 |
| 1.00 | 2.2364804e-07 | -1.0459727e-13 | 1.359681e-08 | 2.2364815e-07 | 2.2762399e-07 | 1.0925951e-05 |
| 3.00 | 19.782059 | 4.9647015e-14 | 0.60797448 | 19.782059 | 28.739616 | 1379.5016 |

[Full metrics and accepted clock offsets](artifacts/leg_hysing/case2_resolved_pressure_gauge_24.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_unit_scales.py
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --model rt0_capillary --duration 0.25 --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_pressure_gauge_24.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --model rt0_capillary --duration 1.0 --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_pressure_gauge_24.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --model rt0_capillary --duration 3.0 --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_resolved_pressure_gauge_24.json
```
