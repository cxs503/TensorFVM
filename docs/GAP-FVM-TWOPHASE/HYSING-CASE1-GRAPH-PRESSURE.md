# Vertex pressure interpolation on Hysing Case 1

Case 1 releases a 0.5 m bubble in a 1 × 2 m tank from rest. Set liquid/gas densities to 1000/100 kg/m³, viscosities to 10/1 Pa·s, gravity to 0.98 m/s² and surface tension to 24.5 N/m. The horizontal walls are no-slip and the side walls free-slip. Hold Youngs phase transport, relative material momentum and the implicit viscous stress fixed. With five-column height curvature and two pressure subcells per direction, compare the four-supported vertex average with tangential cubic interpolation. Repeat each full-tank trajectory twice, retaining the accepted clocks, physical observations and reference hashes. Each pair reproduced the archived history byte for byte.

Interpolate each of TP2D, FreeLIFE and MooNMD at the union of their native time knots and the solver's accepted times. Integrate the square of the piecewise-linear difference from their mean over 0.01–3 s. At 3 s compare the full gas region with each reference polygon separately using the symmetric difference in area. The independent groups' speed RMS spread about their mean is 0.21662 mm/s.

| Cells/diameter | Model | Steps | Speed RMS (mm/s) | Centre height RMS (mm) | Whole-bubble area difference TP2D / FreeLIFE / MooNMD (cm²) |
|---:|---|---:|---:|---:|---|
| 8 | graph_vertices | 151 | 8.8408 | 6.8480 | 102.739 / 120.630 / 100.358 |
| 8 | cubic_graph_vertices | 151 | 8.8744 | 6.8500 | 103.186 / 121.120 / 100.748 |
| 16 | graph_vertices | 427 | 5.9259 | 6.5708 | 111.217 / 113.221 / 113.149 |
| 16 | cubic_graph_vertices | 427 | 5.8345 | 6.7430 | 117.383 / 117.738 / 119.606 |

[case1_graph_vertices_history_8](artifacts/leg_hysing/case1_graph_vertices_history_8.json) · [case1_cubic_graph_vertices_history_8](artifacts/leg_hysing/case1_cubic_graph_vertices_history_8.json) · [case1_graph_vertices_history_16](artifacts/leg_hysing/case1_graph_vertices_history_16.json) · [case1_cubic_graph_vertices_history_16](artifacts/leg_hysing/case1_cubic_graph_vertices_history_16.json) · [case1_graph_pressure_comparison](artifacts/leg_hysing/case1_graph_pressure_comparison.json)

```sh
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
archive=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_matched_specific_jump --pressure-refinement 2 --fourth-order-jump --graph-vertices --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_graph_vertices_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 8 --model rt0_matched_specific_jump --pressure-refinement 2 --fourth-order-jump --cubic-graph-vertices --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_cubic_graph_vertices_history_8.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_matched_specific_jump --pressure-refinement 2 --fourth-order-jump --graph-vertices --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_graph_vertices_history_16.json
python scripts/verify_hysing_bounded_shape.py "$ref" --case 1 --cells 16 --model rt0_matched_specific_jump --pressure-refinement 2 --fourth-order-jump --cubic-graph-vertices --relative-momentum --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_cubic_graph_vertices_history_16.json
python scripts/compare_hysing_case1_specific_pressure.py "$ref" "$archive" --compare-vertices --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_graph_pressure_comparison.json
```
