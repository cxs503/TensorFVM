# Interpolating curvature between graph facets on opposite sides of the tangent

Select height_circular_opposite_extension to extend circular graph curvature to a receiver with an unresolved height graph. Begin with the existing length-weighted face-neighbour estimate. In a 5 × 5 patch, project resolved graph facet midpoints onto the receiving PLIC tangent. Keep facets whose normal agrees within 45 degrees and whose along-tangent separation is at least the cross-tangent separation. On each side take the nearest midpoint in Euclidean distance. Interpolate the two curvatures linearly to the receiver. Where a pair is unavailable, retain the length-weighted estimate. A manufactured linear curvature law with unequal offsets verifies interpolation independently; removing one donor tests the fallback.

Use the same off-centre ellipses and exact tangent turns as the [length-weighted control](HYSING-FACET-LENGTH-DONORS.md). Compare integrated curvature on each exact arc with the negative change of tangent angle; sum absolute discrepancies and divide by 2π. Total enclosed area and turning are separately verified. Repeat all fifteen rows from scratch.

| Cells/side | Axis ratio | Angle (°) | Bracketed cells | Length error (%) | Bracket interpolation error (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 | 4.345214e-06 | 4.350406e-06 |
| 32 | 2 | 0 | 6 | 4.89855 | 5.254408 |
| 32 | 2 | 31 | 4 | 6.765354 | 4.583798 |
| 32 | 4 | 0 | 2 | 60.05513 | 61.3816 |
| 32 | 4 | 31 | 4 | 20.39268 | 20.28739 |
| 64 | 1 | 0 | 2 | 2.153053e-08 | 2.153068e-08 |
| 64 | 2 | 0 | 1 | 1.844663 | 1.824932 |
| 64 | 2 | 31 | 4 | 1.159767 | 1.09149 |
| 64 | 4 | 0 | 8 | 29.70105 | 23.23159 |
| 64 | 4 | 31 | 2 | 24.22646 | 24.22668 |
| 128 | 1 | 0 | 0 | 2.051749e-10 | 2.051749e-10 |
| 128 | 2 | 0 | 0 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 | 0.3868885 | 0.386958 |
| 128 | 4 | 0 | 5 | 5.513083 | 5.512252 |
| 128 | 4 | 31 | 4 | 5.984818 | 4.999155 |

[Full errors, donor counts and geometry](artifacts/leg_hysing/ellipse_tangent_bracket_donors.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_length_weighted_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --opposite-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_tangent_bracket_donors.json
```
