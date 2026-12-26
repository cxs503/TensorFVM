# How much vertical redistribution is unavoidable at fixed cell fractions?

Use three verified 24-cells-per-diameter Hysing Case 2 terminal gas fields and the three published 3 s polygon outlines. Integrate each reference polygon in horizontal bins and normalize each profile by its own gas area. Compare the vertical distributions by the one-dimensional Wasserstein distance, the integral of the absolute difference of cumulative gas fractions over height. This measures mean vertical distance, in metres.

At height fraction t inside a cell with gas fraction f, the gas below the cut ranges from max(0,f+t−1) to min(f,t) of the cell. Sum the extrema and the gas in all lower rows. Within each fine bin monotonicity bounds the two cumulative distributions by their endpoint values. Their separation gives a lower bound valid for every subcell arrangement. An explicit vertical strip in each cell gives a uniform vertical marginal and a feasible upper bound on the minimum. Repeat with 64 and 128 bins per row and verify nesting. Check a manufactured two-row translation with exact distance 2 m. Oppositely directed displacements contribute positively, unlike the [signed centroid difference](HYSING-CASE2-CENTROID-HEIGHT-BOUNDS.md).

| Method | Polygon | Lower bound (mm) | Feasible upper bound (mm) |
|---|---|---:|---:|
| curvature_length | TP2D | 4.5650 | 5.2921 |
| curvature_resolved | TP2D | 4.5938 | 5.3386 |
| resolved_elvira | TP2D | 4.4748 | 5.2168 |
| curvature_length | FreeLIFE | 14.9704 | 15.7325 |
| curvature_resolved | FreeLIFE | 14.8371 | 15.6198 |
| resolved_elvira | FreeLIFE | 14.8762 | 15.6483 |
| curvature_length | MooNMD | 4.2836 | 4.9837 |
| curvature_resolved | MooNMD | 4.4089 | 5.1320 |
| resolved_elvira | MooNMD | 4.9378 | 5.6710 |

[Both resolutions and independently integrated areas](artifacts/leg_hysing/case2_fraction_transport_bounds_24.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_vertical_transport_bounds.py
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_fraction_transport_bounds.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_fraction_transport_bounds_24.json
```
