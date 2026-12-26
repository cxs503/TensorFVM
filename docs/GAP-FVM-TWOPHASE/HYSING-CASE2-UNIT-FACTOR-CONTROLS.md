# Separating velocity and density unit choices in Hysing Case 2

Use the [resolved-donor 8- and 24-cell controls](HYSING-CASE2-UNITS-24.md) with fixed 0.5 m length unit. For each mesh retain the original pair (0.7 m/s, 1000 kg/m³); change only the velocity unit to 0.5 m/s or only the density unit to 1 kg/m³. Use independently adaptive RT0 trajectories, canonical material assembly, and recover pressure with density unit × speed unit squared. Exact unit covariance predicts zero physical differences. The pressure column includes the full pressure datum. Each new run was repeated from rest. This design estimates the effect of changing each unit at the original choice of the other.

| Cells/diameter | Speed unit (m/s) | Density unit (kg/m³) | Maximum pressure difference (Pa) | Maximum velocity difference (m/s) | Fraction difference |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.7 | 1000.0 | 2.079603e-06 | 2.065729e-08 | 3.002963e-08 |
| 8 | 0.5 | 1000.0 | 5.684342e-14 | 0 | 0 |
| 8 | 0.7 | 1.0 | 2.079603e-06 | 2.065729e-08 | 3.002963e-08 |
| 24 | 0.7 | 1000.0 | 19.78206 | 0.01229122 | 0.006018627 |
| 24 | 0.5 | 1000.0 | 5.684342e-14 | 0 | 0 |
| 24 | 0.7 | 1.0 | 19.78206 | 0.01229122 | 0.006018627 |

[Independent clocks, field errors and new gauge diagnostics](artifacts/leg_hysing/case2_unit_factor_controls.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.7 --density-unit 1000.0 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.5 --density-unit 1000.0 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.7 --density-unit 1.0 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.7 --density-unit 1000.0 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.5 --density-unit 1000.0 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --length-unit .5 --velocity-unit 0.7 --density-unit 1.0 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json
```
