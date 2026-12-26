# Angular blending of neighbouring curvature estimates

Use the optional height_circular_angular_extension rule for unresolved graphs with resolved PLIC facets. Let c be the dot product of unit normals on either side of a cell face. The confidence increases linearly from zero at cos(45°) to one for parallel normals. Each supported neighbouring facet contributes its length times this confidence times the donor-minus-local curvature. Divide the sum by the full available donor length and add it to the local value. The local weight absorbs the unused fraction, including on a single-donor stencil. Graph-supported cells keep their original value.

Test gas ellipses in a 1 m square with centre (0.487, 0.493) m, semi-major axis 0.28 m and the indicated axis ratios and rotations. Integrate tangent turning and arc length between exact cell-edge intersections. For liquid outside the ellipse compare curvature times arc length with negative tangent turn and normalize the sum of absolute discrepancies by 2π. Independently check the enclosed area and total turning. A second run reproduced all 15 rows. These tests measure the spatial operator on prescribed geometry. Coupled Case 2 speed, terminal shape and unit covariance require their own trajectories.

| Cells/side | Axis ratio | Angle (°) | Receivers | Length error (%) | Angular error (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 | 4.345214e-06 | 0.0003258926 |
| 32 | 2 | 0 | 6 | 4.89855 | 4.799115 |
| 32 | 2 | 31 | 4 | 6.765354 | 6.240403 |
| 32 | 4 | 0 | 7 | 60.05513 | 33.07789 |
| 32 | 4 | 31 | 8 | 20.39268 | 19.37083 |
| 64 | 1 | 0 | 2 | 2.153053e-08 | 1.729803e-06 |
| 64 | 2 | 0 | 1 | 1.844663 | 1.844196 |
| 64 | 2 | 31 | 4 | 1.159767 | 1.144849 |
| 64 | 4 | 0 | 8 | 29.70105 | 20.22865 |
| 64 | 4 | 31 | 6 | 24.22646 | 20.44149 |
| 128 | 1 | 0 | 0 | 2.051749e-10 | 2.051749e-10 |
| 128 | 2 | 0 | 0 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 | 0.3868885 | 0.3869322 |
| 128 | 4 | 0 | 5 | 5.513083 | 5.451072 |
| 128 | 4 | 31 | 4 | 5.984818 | 5.585116 |

[Length-only control](HYSING-FACET-LENGTH-DONORS.md) · [Numerical record](artifacts/leg_hysing/ellipse_angular_arc_donors.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_length_weighted_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --angular-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_angular_arc_donors.json
```
