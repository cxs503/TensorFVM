# Hysing terminal shape from the enclosed polygon area

The gas-volume circularity uses all conserved gas, including gas below the contour resolution. To measure the geometry of the visible interface, call `interface_geometry(alpha, dx, dy, enclosed_shape=True)`. The observable sums the signed enclosed areas of all raw half-fraction loops, subtracting liquid holes. The denominator includes every boundary. An open trace or gas touching the sampling boundary makes the enclosed-shape measurement unavailable. Existing volume-based circularity and production observations retain their original definitions.

## Controls

An analytic cell mask containing a 10 × 10 gas block, a 4 × 4 liquid hole and a detached 2 × 2 gas block gives 88 cell areas of gas. The marching-squares outline covers 87.5 cell areas; its perimeter is 4(9 + 3 + 1) + 6√2 cell lengths. A wall-connected bubble and a closed liquid island in an external gas region check the validity conditions.

Use the original three terminal FeatFlow polygons for each of the two cases. Independently integrate their area and perimeter, conservatively project onto each grid, then measure the reconstructed enclosed polygon. A positive difference means the grid represents a rounder bubble than the original. Lengths are metres, and areas are square metres. The linked data contain 24 group/grid combinations.

| Case | Group | Cells/diameter | Source polygon circularity | Reconstructed circularity | Signed difference | Visible / source gas loops |
|---:|---|---:|---:|---:|---:|---:|
| 1 | TP2D | 8 | 0.920644 | 0.915273 | -0.005371 | 1 / 1 |
| 1 | TP2D | 48 | 0.920644 | 0.918008 | -0.002636 | 1 / 1 |
| 1 | FreeLIFE | 8 | 0.920151 | 0.914740 | -0.005411 | 1 / 1 |
| 1 | FreeLIFE | 48 | 0.920151 | 0.917098 | -0.003053 | 1 / 1 |
| 1 | MooNMD | 8 | 0.920783 | 0.915439 | -0.005344 | 1 / 1 |
| 1 | MooNMD | 48 | 0.920783 | 0.918456 | -0.002327 | 1 / 1 |
| 2 | TP2D | 8 | 0.714621 | 0.867154 | +0.152534 | 1 / 6 |
| 2 | TP2D | 48 | 0.714621 | 0.734627 | +0.020007 | 3 / 6 |
| 2 | FreeLIFE | 8 | 0.464398 | 0.874876 | +0.410479 | 1 / 4 |
| 2 | FreeLIFE | 48 | 0.464398 | 0.526068 | +0.061671 | 5 / 4 |
| 2 | MooNMD | 8 | 0.514316 | 0.885638 | +0.371322 | 1 / 1 |
| 2 | MooNMD | 48 | 0.514316 | 0.703429 | +0.189113 | 3 / 1 |

This control measures loss of shape information in grid projection and contour extraction. Each source supplies terminal geometry at three seconds. The input fields here come directly from those geometries.

```bash
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_hysing_enclosed_geometry.py tests/test_hysing_gate.py
python scripts/verify_hysing_enclosed_shape.py reference-ff/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/enclosed_shape_controls.json
```

[24 combinations, dimensions and reference SHA-256 digests](artifacts/leg_hysing/enclosed_shape_controls.json) · [Independent FeatFlow source](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)
