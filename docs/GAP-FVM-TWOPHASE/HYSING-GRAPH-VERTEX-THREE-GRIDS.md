# Hysing Case 2 across three interface grids

Apply the [same physical problem and pressure jump](HYSING-GRAPH-VERTEX-TRAJECTORIES.md) at 8, 16 and 32 cells per initial bubble diameter, integrating the full tank from rest to 3 s. Use each grid’s stable time step. For the new finest trajectory require two byte-identical independent integrations. Score the sampled rise speed against the mean of TP2D, FreeLIFE and MooNMD throughout 0.01–3 s. At 3 s clip each reference polygon and the numerical bubble at y = 13/16 m, then average the three symmetric difference areas. Different reference groups also disagree in this lower region.

| Cells/diameter | Speed RMS (mm/s) | Mean skirt symmetric difference (cm²) |
|---:|---:|---:|
| 8 | 12.87996 | 42.27746 |
| 16 | 9.60472 | 31.99657 |
| 32 | 10.06231 | 31.99657 |

[Finest trajectory](artifacts/leg_hysing/rt0_graph_vertices_history_32.json) · [Reference spread and errors](artifacts/leg_hysing/rt0_graph_vertices_three_grid_errors.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_history_16.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_history_32.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_graph_vertices_history_8.json" "$d/rt0_graph_vertices_history_16.json" "$d/rt0_graph_vertices_history_32.json" --check-against "$d/rt0_graph_vertices_three_grid_errors.json"
```
