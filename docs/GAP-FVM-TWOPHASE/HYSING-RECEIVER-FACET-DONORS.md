# Including the receiving facet in a curvature estimate

Use the optional height_circular_local_length_extension rule for unresolved graphs with resolved PLIC facets. Sum the resolved local PLIC facet curvature times its own reconstructed length together with aligned donor curvatures times their lengths. Divide by the sum of all participating lengths. This gives a convex average of the native local estimate and the donor-only estimate. Keeping the receiving facet in the denominator limits the influence of a single short donor. Graph-supported cells keep their original value.

Test gas ellipses in a 1 m square with centre (0.487, 0.493) m, semi-major axis 0.28 m and the indicated axis ratios and rotations. Integrate tangent turning and arc length between exact cell-edge intersections. For liquid outside the ellipse compare curvature times arc length with negative tangent turn and normalize the sum of absolute discrepancies by 2π. Independently check the enclosed area and total turning. A second run reproduced all 15 rows. For the aligned 4:1 ellipse on the 64-cell grid, including the receiver reduces relative L1 from 29.70105% to 12.78517%. The circle error increases on the two coarser grids. These tests measure the spatial operator on prescribed geometry. Coupled Case 2 speed, terminal shape and unit covariance require their own trajectories.

| Cells/side | Axis ratio | Angle (°) | Receivers | Length error (%) | Receiver-inclusive error (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 3 | 4.345214e-06 | 0.004922208 |
| 32 | 2 | 0 | 6 | 4.89855 | 4.816622 |
| 32 | 2 | 31 | 4 | 6.765354 | 3.768882 |
| 32 | 4 | 0 | 7 | 60.05513 | 22.05323 |
| 32 | 4 | 31 | 8 | 20.39268 | 17.39962 |
| 64 | 1 | 0 | 2 | 2.153053e-08 | 1.900849e-05 |
| 64 | 2 | 0 | 1 | 1.844663 | 1.84365 |
| 64 | 2 | 31 | 4 | 1.159767 | 1.026871 |
| 64 | 4 | 0 | 8 | 29.70105 | 12.78517 |
| 64 | 4 | 31 | 6 | 24.22646 | 15.52118 |
| 128 | 1 | 0 | 0 | 2.051749e-10 | 2.051749e-10 |
| 128 | 2 | 0 | 0 | 0.641567 | 0.641567 |
| 128 | 2 | 31 | 1 | 0.3868885 | 0.3872066 |
| 128 | 4 | 0 | 5 | 5.513083 | 5.398729 |
| 128 | 4 | 31 | 4 | 5.984818 | 4.078155 |

[Length-only control](HYSING-FACET-LENGTH-DONORS.md) · [Numerical record](artifacts/leg_hysing/ellipse_local_length_arc_donors.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_length_weighted_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --include-receiver-facet --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_local_length_arc_donors.json
```
