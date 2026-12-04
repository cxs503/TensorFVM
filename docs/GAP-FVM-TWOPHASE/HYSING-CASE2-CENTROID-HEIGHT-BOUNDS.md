# Sharp gas centroid height bounds from terminal liquid fractions

For the three 24-cell Case 2 trajectories in the [height budget](HYSING-CASE2-HEIGHT-CLOSURE.md), hold all terminal volume fractions fixed. Let f denote a cell gas fraction, h the row height and j its zero-based row index. Placing all gas in the lowest possible horizontal strip puts its center at h(j + f/2). Moving the strip to the top raises that center by h(1 − f). Gas-area-weighted sums of these positions give achievable lower and upper heights. The interval midpoint must reproduce the recorded cell-center observation. Any PLIC placement and any connected reconstruction consistent with the fractions must fit inside. The extremizers may be disconnected. The distance of each independent height to the interval bounds the error remaining after any subcell rearrangement.

Use gas_centroid_height_bounds(alpha, dy) from tensorfvm.twophase_gap.hysing_gate. Check the two extreme strips analytically on a two-row grid and integrate the Youngs and ELVIRA polygons independently. Compare with the three hash-verified published heights at 3 s.

| Trajectory | Half-width (mm) | Minimum TP2D error (mm) | Minimum FreeLIFE error (mm) | Minimum MooNMD error (mm) |
|---|---:|---:|---:|---:|
| curvature_length | 0.4367 | 2.0266 | 15.1329 | 2.3570 |
| curvature_resolved | 0.4573 | 1.8934 | 14.9998 | 2.2238 |
| resolved_elvira | 0.4466 | 1.9325 | 15.0389 | 2.2629 |

[Reference heights, bounds and both polygon estimates](artifacts/leg_hysing/case2_centroid_height_bounds_24.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_gate.py -k gas_centroid_height_bounds
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_centroid_height_bounds.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_centroid_height_bounds_24.json
```
