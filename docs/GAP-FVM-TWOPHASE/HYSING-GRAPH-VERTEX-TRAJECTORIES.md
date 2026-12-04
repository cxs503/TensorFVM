# Coupled Hysing Case 2 trajectories with four supported vertex heights

Use the 0.5 m bubble, 1 × 2 m tank, gas/liquid densities 1/1000 kg/m³, viscosities 0.1/10 Pa·s, gravity 0.98 m/s² and surface tension 1.96 N/m. Keep five-column curvature, two pressure subcells per axis and relative phase momentum fixed. Compare the [original](HYSING-FIVE-HEIGHT-INTERFACE-TRACTION.md) and [four-supported](HYSING-GRAPH-VERTEX-JUMP.md) vertex jumps. Score velocity against the mean of TP2D, FreeLIFE and MooNMD over 0.01–3 s; score the terminal gas region below 13/16 m by the mean symmetric difference against their individual outlines. Each new trajectory has two byte-identical independent integrations.

| Cells/diameter | Original speed RMS (mm/s) | Four-supported speed RMS | Original skirt difference (cm²) | Four-supported skirt difference |
|---:|---:|---:|---:|---:|
| 8 | 13.04259 | 12.87996 | 42.48601 | 42.27746 |
| 16 | 9.86783 | 9.60472 | 31.99657 | 31.99657 |

[rt0_graph_vertices_history_8](artifacts/leg_hysing/rt0_graph_vertices_history_8.json) · [rt0_graph_vertices_history_16](artifacts/leg_hysing/rt0_graph_vertices_history_16.json) · [rt0_graph_vertices_moving_errors](artifacts/leg_hysing/rt0_graph_vertices_moving_errors.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_history_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_matched_specific_jump --relative-momentum --pressure-refinement 2 --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_graph_vertices_history_8.json" "$d/rt0_graph_vertices_history_16.json" --check-against "$d/rt0_graph_vertices_moving_errors.json"
```
