# Converting the Hysing bubble observables back to SI

Use the 1 m × 2 m tank with a radius 0.25 m disk centered at (0.5, 0.5) m. Use free-slip vertical walls, no-slip horizontal walls, zero initial velocity and the two published material sets. The liquid density is 1000 kg/m³, viscosity 10 Pa·s and downward gravitational acceleration 0.98 m/s². Case 1 uses gas density 100 kg/m³, gas viscosity 1 Pa·s and surface tension 24.5 N/m. Case 2 uses 1 kg/m³, 0.1 Pa·s and 1.96 N/m respectively. [Hysing et al., Table I](https://doi.org/10.1002/fld.1934).

Independent dimensional scales follow from D = 0.5 m and U = √(gD) = 0.7 m/s. The clock is D/U = 5/7 s, the pressure scale is 490 Pa and the dynamic viscosity scale is 350 Pa·s. Both cases have Re = 35. Using the paper's liquid-density convention, Eo = ρₗgD²/σ is 10 or 125. Multiply dimensionless area by D², each centroid coordinate by D, and rise velocity by U. Circularity, the perimeter of an equal-area circle divided by the measured perimeter, has unit scale. For the exact initial disk the area is π/16 m² and the centroid height is 0.5 m.

Starting each run from the exact disk fractions, advance to 0.1 s (0.14 bubble time units) in both unit systems. The table gives absolute differences after conversion to SI. The velocity observable is gas-fraction-weighted and uses the arithmetic mean of adjacent vertical faces in each cell.

| Case | Cells/diameter | Steps | Area (m²) | Centroid x (m) | Centroid y (m) | Rise speed (m/s) | Circularity |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 6 | 5.551e-17 | 2.776e-16 | 1.110e-16 | 1.180e-16 | 0.000e+00 |
| 1 | 16 | 15 | 0.000e+00 | 1.110e-16 | 2.220e-16 | 2.082e-17 | 2.220e-16 |
| 2 | 8 | 22 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.441e-16 |
| 2 | 16 | 91 | 2.776e-17 | 0.000e+00 | 1.110e-16 | 2.776e-17 | 4.441e-16 |

The archive includes each SI and dimensionless value, its scale and the observed difference. Both solutions are computed by the same solver. Agreement measures consistency of the observation and unit conversion. Physical trajectory and breakup errors are evaluated against [independent FEATFLOW results](HYSING-FULL-BREAKUP-GRIDS.md).

```sh
python -m pip install -e '.[benchmark]' pytest
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_units.py --duration 0.1 --vof-scheme plic --exact-disc --conservative-stress --harmonic-vertex --material-momentum
python -m pytest -q tests/test_hysing_gate.py -k dimensionless_bubble_observables
```

[Four paired runs and their field and observable errors](artifacts/leg_hysing/observable_unit_scales.json)
