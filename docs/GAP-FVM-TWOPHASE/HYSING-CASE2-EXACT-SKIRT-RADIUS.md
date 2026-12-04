# Exact mean radius within the reconstructed Case 2 skirt

Use the [resolved curvature-weight trajectories on the 16-cell mesh](HYSING-CASE2-CURVATURE-SKIRT-PLACEMENT.md) and the [strip integration study](HYSING-CASE2-CURVATURE-SKIRT-RADIUS.md). At 3 s integrate over 9/16–10/16 m. The centreline is a grid face, so distance to that line is affine within each cell. Integrate it from the cell-centre radius times gas volume plus the centred horizontal gas moment times the signed cell width. Normalize each shape by its own area. The simulation integrates Youngs gas polygons; the external reference integrates the original outlines. The analytic rectangle test crosses the centreline with unequal half-widths and verifies both the area and the exact mean radius. A missing radius indicates insufficient gas for normalization. Strip errors below are the sampled signed radius difference minus the exact polygon value. They quantify integration of a fixed geometry.

| Weight | Group | Simulated radius (mm) | Reference radius (mm) | Reference minus simulated (mm) | 1 strip error (µm) | 4 strip error (µm) | 16 strip error (µm) |
|---|---|---:|---:|---:|---:|---:|---:|
| fraction_weight | TP2D | 285.59322 | 296.70475 | 11.11154 | -972.07263 | -46.84264 | 2.14511 |
| fraction_weight | FreeLIFE | 285.59322 | 308.90465 | 23.31144 | -817.44970 | -63.46212 | 0.64438 |
| fraction_weight | MooNMD | 285.59322 | — | — | — | — | — |
| length_weight | TP2D | 283.29137 | 296.70475 | 13.41338 | -1101.07515 | -73.89518 | 1.70824 |
| length_weight | FreeLIFE | 283.29137 | 308.90465 | 25.61328 | -946.45223 | -90.51466 | 0.20751 |
| length_weight | MooNMD | 283.29137 | — | — | — | — | — |

[Moment values and signed integration errors](artifacts/leg_hysing/case2_exact_skirt_radius_16.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_skirt_radius.py tests/test_hysing_vertical_transport.py
python scripts/verify_hysing_skirt_radius_moments.py "$ref" "$d" --check-against "$d/case2_exact_skirt_radius_16.json"
```
