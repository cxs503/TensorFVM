# Case 2 pressure on a common physical observation clock

Use the resolved-donor RT0 Case 2 solver with canonical material assembly in SI and in units of 0.5 m, 0.7 m/s and 1000 kg/m³. Run from rest to 3 s with a separately adaptive step in each unit system. Evaluate the converted pressure (unit 490 Pa) at every accepted SI time by piecewise-linear interpolation of the two bracketing pressure fields. Test interpolation independently on an affine time history. Recover the step counts and final raw maximum pressure difference of the [independent endpoint benchmark](HYSING-CASE2-UNITS-24.md). A time-unit change predicts zero physical pressure difference.

Remove the global mean of each field difference and take the maximum absolute residual across cells and accepted times in each quarter-second interval. Also compare the nearest converted pressure sample to its interpolated value on the SI clock. These two maxima may occur at different cells or steps; the sampling correction quantifies sensitivity to observation time. The integration clocks remain independent.

| Window end (s) | 8-cell pressure error (Pa) | 8-cell sampling correction (Pa) | 24-cell pressure error (Pa) | 24-cell sampling correction (Pa) |
|---:|---:|---:|---:|---:|
| 0.25 | 1.44377e-11 | 0 | 5.61479e-05 | 2.22051e-12 |
| 0.50 | 7.68638e-08 | 5.3848e-10 | 0.000169228 | 1.59886e-06 |
| 0.75 | 1.77868e-07 | 6.00591e-09 | 5.56094e-05 | 2.63167e-06 |
| 1.00 | 8.51063e-08 | 8.85621e-10 | 2.70726e-05 | 4.57472e-07 |
| 1.25 | 4.20542e-05 | 6.736e-09 | 7.8092e-05 | 1.39969e-06 |
| 1.50 | 4.06647e-06 | 3.24887e-07 | 0.000123148 | 1.27782e-06 |
| 1.75 | 4.30746e-06 | 2.76519e-06 | 6.17745e-05 | 5.26568e-06 |
| 2.00 | 9.68655e-06 | 1.87975e-06 | 2.23483e-05 | 9.3026e-06 |
| 2.25 | 2.06956e-05 | 4.82188e-06 | 0.000495977 | 4.7421e-05 |
| 2.50 | 3.83774e-05 | 3.58118e-05 | 0.0206959 | 0.000484679 |
| 2.75 | 0.000121738 | 2.11052e-05 | 39.1803 | 0.0481313 |
| 3.00 | 3.79742e-05 | 4.94148e-06 | 82.9994 | 1.75498 |

[Accepted sample counts, maxima and occurrence times](artifacts/leg_hysing/case2_time_aligned_pressure.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_time_aligned_pressure.py
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_time_aligned_pressure.json
python scripts/verify_hysing_time_aligned_pressure.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weight_units_three_grids.json --cells 24 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_time_aligned_pressure.json
```
