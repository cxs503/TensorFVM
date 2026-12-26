# Sensitivity of curvature transfer to subcell placement

Rotate an ellipse with semiaxes 0.28 and 0.07 m by 31° in a 1 m square. Translate its centre from (0.5, 0.5) m by the offset pair in mesh spacings. Integrate the exact gas area per cell. Independently split the parametric ellipse at Cartesian face crossings, integrate arc length by 12-point quadrature and compute tangent-angle change analytically. The relative L1 error is the sum of the absolute difference between curvature times length and the signed turn per cell, divided by 2π. [Curvature transfer and donor weights](HYSING-FACET-LENGTH-DONORS.md) describe the numerical operators. At each placement the two weightings use identical receivers. The native column uses local curvature without neighbour extension.

| Cells/side | x offset | y offset | Receiver cells on arc | Native error (%) | Fraction-weighted (%) | Length-weighted (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.125 | 0.125 | 7 | 17.04461 | 26.45063 | 26.35866 |
| 32 | 0.125 | 0.625 | 6 | 11.49147 | 12.18201 | 12.14404 |
| 32 | 0.625 | 0.125 | 6 | 21.48881 | 24.21708 | 24.21798 |
| 32 | 0.625 | 0.625 | 8 | 22.95171 | 31.65206 | 31.65348 |
| 64 | 0.125 | 0.125 | 4 | 7.20481 | 19.18194 | 19.18194 |
| 64 | 0.125 | 0.625 | 5 | 12.27744 | 24.68312 | 24.68309 |
| 64 | 0.625 | 0.125 | 4 | 7.79532 | 14.72462 | 14.72462 |
| 64 | 0.625 | 0.625 | 5 | 7.56664 | 22.21781 | 22.21781 |
| 128 | 0.125 | 0.125 | 4 | 2.52290 | 5.18793 | 5.06331 |
| 128 | 0.125 | 0.625 | 3 | 3.37739 | 4.80067 | 4.91766 |
| 128 | 0.625 | 0.125 | 4 | 2.47275 | 7.28139 | 7.28139 |
| 128 | 0.625 | 0.625 | 3 | 2.80689 | 5.99328 | 5.79205 |

Length weighting reduces the overall error relative to fraction weighting at 5 of these 12 placements. The JSON also reports the contribution from receiver cells, area closure and total turning-angle closure.

[Full offset study](artifacts/leg_hysing/ellipse_subcell_offsets.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py
python scripts/verify_ellipse_subcell_offsets.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_subcell_offsets.json
```
