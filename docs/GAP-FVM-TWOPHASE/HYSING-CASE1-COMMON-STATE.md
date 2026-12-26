# Common-state unit replay for Hysing Case 1

Repeat the [single-step experiment](HYSING-RT0-COMMON-STATE-UNITS.md) with the first published material pair (liquid/gas density 1000/100 kg/m³, viscosity 10/1 Pa·s, surface tension 24.5 N/m). Gravity, initial circle and tank are unchanged. For each rule independently evolve its native SI trajectory. Before each accepted step reset the conventional system to the native fraction, velocity and pressure in units 0.5 m, 0.7 m/s and 1000 kg/m³. Keep sweep parity and physical step size identical. Both solvers use canonical density assembly. Each rule follows its own SI state sequence, so equal step indices across different rules need not denote identical states.

The independent dimensional-covariance reference is zero for every physical field difference. Entries are maximum absolute discrepancies followed by the accepted step at which each occurred. They are maxima over the entire grid and trajectory. See the [separately evolved endpoints and three external references](HYSING-CASE1-RESOLVED-FACE.md) for cumulative and physical errors.

| Cells/diameter | Rule | Material increment (m/s) | Predictor (m/s) | Capillary force (N/m³) | Corrected velocity (m/s) | Pressure (Pa) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | height_circular_extended | 1.5126e-11 (105) | 1.512599e-11 (105) | 2215.557 (148) | 0.0581707 (148) | 59.85185 (148) |
| 8 | height_circular_resolved_extension | 1.614573e-09 (105) | 1.614573e-09 (105) | 1.218723e-10 (146) | 9.088401e-10 (105) | 2.177875e-07 (105) |
| 16 | height_circular_extended | 4.065858e-09 (289) | 4.065858e-09 (289) | 3834.515 (287) | 0.02437975 (287) | 42.71072 (287) |
| 16 | height_circular_resolved_extension | 9.147742e-09 (285) | 9.147742e-09 (285) | 9.458745e-11 (320) | 2.584547e-09 (285) | 3.814179e-06 (285) |

[case1_common_state_height_circular_extended_8](artifacts/leg_hysing/case1_common_state_height_circular_extended_8.json) · [case1_common_state_height_circular_resolved_extension_8](artifacts/leg_hysing/case1_common_state_height_circular_resolved_extension_8.json) · [case1_common_state_height_circular_extended_16](artifacts/leg_hysing/case1_common_state_height_circular_extended_16.json) · [case1_common_state_height_circular_resolved_extension_16](artifacts/leg_hysing/case1_common_state_height_circular_resolved_extension_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_rt0_common_state.py --case 1 --cells 8 --units .5 .7 1000 --face-curvature height_circular_extended --check-against "$d/case1_common_state_height_circular_extended_8.json"
python scripts/verify_hysing_rt0_common_state.py --case 1 --cells 8 --units .5 .7 1000 --face-curvature height_circular_resolved_extension --check-against "$d/case1_common_state_height_circular_resolved_extension_8.json"
python scripts/verify_hysing_rt0_common_state.py --case 1 --cells 16 --units .5 .7 1000 --face-curvature height_circular_extended --check-against "$d/case1_common_state_height_circular_extended_16.json"
python scripts/verify_hysing_rt0_common_state.py --case 1 --cells 16 --units .5 .7 1000 --face-curvature height_circular_resolved_extension --check-against "$d/case1_common_state_height_circular_resolved_extension_16.json"
```
