# Can cell volume fractions locate an unresolved horizontal gas film?

Use Hysing Case 2 material properties, 48 × 96 cells in a 1 × 2 m tank, g = 0.98 m/s², and a planar liquid–gas–liquid stack. The lower and upper gas surfaces have zero curvature. Advance one 0.1 ms RT0 step from rest, once in SI and once in units of 0.5 m, 0.7 m/s and 1000 kg/m³. Integrate the weight above each height with zero pressure at the top. Split each row at both interfaces and average the piecewise-linear head by trapezoids. Subtract the mean of the solver-minus-reference error to remove the pressure datum. Rows are zero-indexed.

| Bottom / dy | Top / dy | Row 48 exact mean (Pa) | Maximum centered error (Pa) |
|---:|---:|---:|---:|
| 42.25 | 52.75 | 883.107604 | 7.16227e-12 |
| 48 | 48.25 | 969.154284 | 1.89223 |
| 48.375 | 48.625 | 967.242135 | 7.7307e-12 |
| 48.75 | 49 | 965.329987 | 1.89223 |

In the three thin-film controls the gas occupies one quarter of row 48, and its two surfaces translate together. These controls have identical cell fractions and identical numerical pressure. The exact row average differs by 3.824297 Pa between the lowest and highest placement, equal to Δρ g × (film thickness) × (vertical shift) / dy. Pressure agreement for a centered film cannot determine the two interface positions. This is a flat, single-step control for interpreting an unresolved film, with a separately resolved 10.5-cell layer as a baseline.

[Raw pressure, fraction and velocity measurements](artifacts/leg_hysing/case2_horizontal_gas_film.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_horizontal_film.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_horizontal_gas_film.json
```
