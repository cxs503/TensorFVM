# Where does the unit-conversion pressure discrepancy occur?

Run resolved-donor Case 2 from rest to 3 s with independent adaptive steps in SI and in units of 0.5 m, 0.7 m/s and 1000 kg/m³. Recover pressure in Pa, subtract the converted pressure from SI cell by cell, then remove the full-grid mean. The unit-covariance reference is zero; physical speed and shape have separate external references. Compare the [original endpoint maxima](HYSING-CASE2-UNITS-24.md) and [gauge audit](HYSING-CASE2-PRESSURE-GAUGE-24.md).

Use both liquid-fraction fields. A cell is gas when both fractions are at most 1e−6 and liquid when both are at least 1−1e−6. The remaining cells include unresolved mixtures and phase disagreement. The shares use the sum of squared centered pressure residuals over the uniform grid. Regional RMS uses the local cell count. These are spatial locations of disagreement; pressure is coupled across regions by the projection.

| Cells/diameter | Region | Cell count | Regional RMS (Pa) | Share of squared pressure error |
|---:|---|---:|---:|---:|
| 8 | gas | 34 | 9.797458e-08 | 1.1424% |
| 8 | liquid | 412 | 1.505806e-07 | 32.7004% |
| 8 | mixed or disagreeing | 66 | 5.351284e-07 | 66.1572% |
| 24 | gas | 389 | 0.03909375 | 0.0349% |
| 24 | liquid | 4043 | 0.567039 | 76.3214% |
| 24 | mixed or disagreeing | 176 | 1.512665 | 23.6437% |

[Region budgets, signed peak and coordinates](artifacts/leg_hysing/case2_phase_pressure_residuals.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_unit_scales.py
python scripts/verify_rt0_independent_clocks.py --cells 8 --case 2 --duration 3 --density-unit 1000 --length-unit .5 --velocity-unit .7 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --pressure-gauge --pressure-regions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_residuals.json
python scripts/verify_rt0_independent_clocks.py --cells 24 --case 2 --duration 3 --density-unit 1000 --length-unit .5 --velocity-unit .7 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --pressure-gauge --pressure-regions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_residuals.json
```
