# Lateral placement of Hysing Case 2 skirt gas at three seconds

The [height profiles](HYSING-LEADING-SKIRT-HEIGHT-PROFILES.md) identify the 9/16–10/16 m band as the largest contributor to mean missing and excess area on the 24-cells-per-diameter grid. Use the four archived terminal fields and the original TP2D, FreeLIFE and MooNMD polygons. The tank is 1 × 2 m, the initial bubble diameter is 0.5 m, and liquid/gas density and viscosity are 1000/1 kg/m³ and 10/0.1 Pa s. Gravity is 0.98 m/s² and surface tension is 1.96 N/m.

Clip the Youngs reconstruction into 1, 4 and 16 vertical strips per cell. Integrate each reference polygon separately on the same strips and check the two areas against their archived polygon budgets within 1e−12 m². Fold the area about x = 0.5 m and normalize the two profiles separately. The integral of the absolute difference between their cumulative distributions is the radial Wasserstein distance W1. The signed mean radius difference is positive when the reference lies farther toward the walls. Treat areas at or below the closure tolerance as unresolved and leave their normalized distances undefined. A left-right reflection can preserve the radial profile, so the archive also includes horizontal W1 and both left-half areas.

| Cells/diameter | Model | Reference | Gas (cm²) | Reference (cm²) | Reference minus solver radius (mm) | Radial W1 (mm) |
|---:|---|---|---:|---:|---:|---:|
| 16 | rt0_capillary | TP2D | 16.056 | 17.568 | 1.292 | 1.888 |
| 16 | rt0_capillary | FreeLIFE | 16.056 | 21.791 | 13.490 | 13.490 |
| 16 | rt0_capillary | MooNMD | 16.056 | 0.000 | — | — |
| 16 | rt0_subcells2 | TP2D | 0.000 | 17.568 | — | — |
| 16 | rt0_subcells2 | FreeLIFE | 0.000 | 21.791 | — | — |
| 16 | rt0_subcells2 | MooNMD | 0.000 | 0.000 | — | — |
| 24 | rt0_capillary | TP2D | 10.768 | 17.568 | 32.508 | 32.508 |
| 24 | rt0_capillary | FreeLIFE | 10.768 | 21.791 | 44.708 | 44.708 |
| 24 | rt0_capillary | MooNMD | 10.768 | 0.000 | — | — |
| 24 | rt0_subcells2 | TP2D | 8.820 | 17.568 | 18.332 | 22.927 |
| 24 | rt0_subcells2 | FreeLIFE | 8.820 | 21.791 | 30.532 | 33.259 |
| 24 | rt0_subcells2 | MooNMD | 8.820 | 0.000 | — | — |

At 24 cells/diameter both nonempty references place gas farther from the centreline in both models. MooNMD has no gas in this band. At 16 cells/diameter the subcell model has only roundoff-level gas there. Across resolved comparisons the maximum change in radial W1 from 4 to 16 strips per cell is 0.1672 mm. Subdivision measures integration sensitivity within a fixed field. It does not refine the flow solution.

[All 36 comparisons and input hashes](artifacts/leg_hysing/skirt_lateral_distance.json)

```sh
python -m pip install -e '.[dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src:scripts
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_hysing_skirt_radius.py tests/test_hysing_vertical_transport.py
python scripts/verify_hysing_skirt_radius.py "$ref" "$archive" --check-against "$archive/skirt_lateral_distance.json"
```
