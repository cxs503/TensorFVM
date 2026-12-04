# Hysing Case 2 with synchronized stable time steps

Run the resolved-donor RT0 Case 2 bubble from rest to 3 s, with canonical material assembly in SI and in units of 0.5 m, 0.7 m/s and 1000 kg/m³. Advance both states by the smaller stable physical step. Compute each step limit and all fields from the respective state. Unit covariance predicts a zero field difference. Compare with the [independently stepped unit regression](HYSING-CASE2-UNITS-24.md). The two endpoint pressure columns are raw field differences. The trajectory peak removes the spatial mean at each step.

| Cells/diameter | Steps | Independent endpoint (Pa) | Shared endpoint (Pa) | Peak mean-free (Pa) | Endpoint fraction | Endpoint velocity (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 767 | 2.0796e-06 | 1.0323e-06 | 6.29122e-05 | 1.44769e-08 | 1.10359e-08 |
| 24 | 6697 | 19.7821 | 0.521258 | 87.7374 | 0.00187979 | 0.00130802 |

[First threshold crossings, positions and recovered clock errors](artifacts/leg_hysing/case2_shared_stable_step.json). Each row was reproduced in two independent executions.

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_shared_stable_step.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_shared_stable_step.json
python scripts/verify_hysing_shared_stable_step.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 24 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_shared_stable_step.json
```
