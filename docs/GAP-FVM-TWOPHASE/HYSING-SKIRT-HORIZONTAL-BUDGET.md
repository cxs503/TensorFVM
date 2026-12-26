# Where gas leaves the lower part of the Hysing Case 2 bubble

Use the [Case 2 graph-vertex trajectories](HYSING-GRAPH-VERTEX-TRAJECTORIES.md) and their SI material properties. Replay the four-cell pressure vertex rule on the archived 8- and 16-cell-per-diameter clocks. Divide the 1 m wide domain below y = 13/16 m into four equal columns. Count the two directions across each face separately. In every accepted window compare the inventory change to the net face transport, compression and bounding corrections. Check each column to 1e-12 m² and compare the full-width inventory and both vertical transports with the original thirteen-band replay.

| Cells/diameter | Window (s) | x interval (m) | Start (cm²) | End (cm²) | Up through top (cm²) | Down through top (cm²) | Net side inflow (cm²) |
|---:|---|---|---:|---:|---:|---:|---:|
| 8 | 2.50178–2.75338 | 0–0.25 | 19.210443 | 11.944045 | 12.306780 | 5.040383 | -0.000000 |
| 8 | 2.50178–2.75338 | 0.25–0.5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 2.50178–2.75338 | 0.5–0.75 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 2.50178–2.75338 | 0.75–1 | 19.211721 | 11.944798 | 12.305150 | 5.038227 | 0.000000 |
| 16 | 2.50093–2.75013 | 0–0.25 | 19.837215 | 0.000384 | 22.507854 | 2.671022 | -0.000000 |
| 16 | 2.50093–2.75013 | 0.25–0.5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 16 | 2.50093–2.75013 | 0.5–0.75 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 16 | 2.50093–2.75013 | 0.75–1 | 19.837497 | 0.000387 | 22.508403 | 2.671293 | -0.000000 |

At 3 s, clip each independent reference contour at the same height. Signed error is computed minus reference.

| Cells/diameter | Reference | Computed (cm²) | Reference (cm²) | Error (cm²) |
|---:|---|---:|---:|---:|
| 8 | TP2D | 12.416849 | 22.052496 | -9.635647 |
| 8 | FreeLIFE | 12.416849 | 51.906494 | -39.489644 |
| 8 | MooNMD | 12.416849 | 22.030721 | -9.613871 |
| 16 | TP2D | 0.000000 | 22.052496 | -22.052496 |
| 16 | FreeLIFE | 0.000000 | 51.906494 | -51.906494 |
| 16 | MooNMD | 0.000000 | 22.030721 | -22.030721 |

[8 cells](artifacts/leg_hysing/rt0_graph_vertices_horizontal_budget_8.json) · [16 cells](artifacts/leg_hysing/rt0_graph_vertices_horizontal_budget_16.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_graph_vertices_history_8.json" --horizontal-budget --check-against "$d/rt0_graph_vertices_horizontal_budget_8.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_graph_vertices_history_16.json" --horizontal-budget --check-against "$d/rt0_graph_vertices_horizontal_budget_16.json"
```
