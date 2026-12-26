# A phase pressure contrast independent of row-wise pressure offsets

On a uniform rectangular mesh fit pᵢⱼ = aⱼ + J fᵢⱼ to the cell pressures, with gas fraction f = 1 − α. Subtract each row mean from both p and f, then take their inner product divided by the squared norm of the centered fraction. Every row may have its own background pressure. Mixed cells contribute according to their measured fractions. Call row_adjusted_phase_pressure(alpha, pressure) in tensorfvm.twophase_gap.hysing_gate. The returned coefficient J has the input pressure unit. Rows with no cross-stream phase variation carry no information on J; an entirely stratified field cannot identify it.

Check a manufactured fractional field and an independent least-squares fit with one free intercept per row. For a physical benchmark start a 0.25 m radius Hysing gas disk from rest without gravity, using explicit RT0 capillary work and resolved circular-graph donors. Advance one stable 0.1 ms step in SI and in conventional bubble units. The two-dimensional Laplace jump is σ/R: 98 Pa for Case 1 and 7.84 Pa for Case 2. Add a row-dependent offset to the computed pressure and check invariance. Under non-static flow J measures the pressure component correlated with the phase fraction after removing row offsets. A dynamical pressure signal may contribute to that component.

| Case | Cells/diameter | Exact jump (Pa) | SI fit (Pa) | Rescaled fit (Pa) | SI signed error (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 98.00000 | 99.0859502 | 99.0859502 | 1.108112 |
| 1 | 16 | 98.00000 | 98.0003709 | 98.0003709 | 0.0003785052 |
| 1 | 24 | 98.00000 | 97.9893953 | 97.9893953 | -0.01082113 |
| 2 | 8 | 7.84000 | 7.9263952 | 7.9263952 | 1.101979 |
| 2 | 16 | 7.84000 | 7.8400300 | 7.8400300 | 0.0003822202 |
| 2 | 24 | 7.84000 | 7.8391642 | 7.8391642 | -0.01066113 |

[All twelve runs, independent fits and maximum velocities](artifacts/leg_hysing/row_pressure_laplace_contrast.json) · [Pure-phase mask control](HYSING-RESTING-DISC-PRESSURE.md)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_gate.py -k row_adjusted_phase_pressure
python scripts/verify_hysing_row_pressure_contrast.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/row_pressure_laplace_contrast.json
```
