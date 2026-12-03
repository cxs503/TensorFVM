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

## Gas shape and independent velocity during the first 0.1 s

Use the material sets above with exact disk fractions, PLIC material momentum, conservative stress, harmonic vertex viscosity and height/parabolic curvature. Integrate the area-normalised covariance of the reconstructed gas about its own centroid in each unit system. Each covariance component scales with D² = 0.25 m². The axis aspect sqrt(Cxx/Cyy) has unit scale. The initial solid disk of radius 0.25 m has Cxx = Cyy = R²/4 = 0.015625 m² and Cxy = 0. Exact disk fractions preserve the initial area while the straight interface reconstruction introduces a small second-moment discrepancy. A tilted ellipse test separately exercises a nonzero cross term.

At 0.1 s (dimensionless time 0.14), the largest covariance conversion discrepancy over four paired runs is 3.83 × 10⁻¹⁷ m² or less. Compare the computed speed with each group's finest available FEATFLOW time history, using linear interpolation between bracketing samples. All three groups supply circularity and height. TP2D and FreeLIFE supply area. The MooNMD tables fill the area column with zeros for every time sample, so its area and signed area discrepancy are archived as null. The published terminal outlines describe a later instant and provide no direct early-time covariance measurement.

| Case | Cells/diameter | Initial horizontal variance error (m²) | Speed minus TP2D (mm/s) | Minus FreeLIFE (mm/s) | Minus MooNMD (mm/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | +2.8383 × 10⁻⁷ | −1.848 | −1.187 | −1.933 |
| 1 | 16 | +4.3957 × 10⁻⁸ | −0.384 | +0.276 | −0.470 |
| 2 | 8 | +2.8383 × 10⁻⁷ | −1.261 | +0.007 | −0.869 |
| 2 | 16 | +4.3957 × 10⁻⁸ | −0.224 | +1.044 | +0.168 |

[Paired solver outputs and maximum field conversion errors](artifacts/leg_hysing/early_shape_unit_pairs.json) · [Per-group input hashes, SI reference values and signed differences](artifacts/leg_hysing/early_shape_unit_references.json) · [Published data](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex > /tmp/shape-units.json
python scripts/compare_hysing_shape_units.py /tmp/shape-units.json reference-ff/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/early_shape_unit_references.json
python -m pytest -q tests/test_plic_phase_covariance.py tests/test_hysing_gate.py -k 'covariance or dimensionless_bubble_observables'
```
