# Overlap with each Hysing reference skirt for viscosity and vertex-pressure variants

Take the [two viscosity samplings](HYSING-PARENT-VISCOSITY-TRAJECTORIES.md) and [two vertex-pressure rules](HYSING-GRAPH-VERTEX-TRAJECTORIES.md) at 8 and 16 cells per bubble diameter in the 3 s Case 2 window. Clip the original TP2D, FreeLIFE and MooNMD gas outlines below 13/16 m. Their individual skirt areas are 22.05250, 51.90649 and 22.03072 cm². Divide each stored geometric intersection by the corresponding independently integrated reference area to obtain recall. Reconstruct simulated area from union and intersection and check consistency across all three groups.

| Variant | Cells/diameter | Simulated skirt (cm²) | TP2D recall (%) | FreeLIFE recall (%) | MooNMD recall (%) |
|---|---:|---:|---:|---:|---:|
| Subcell viscosity | 8 | 5.2119 | 9.395e-14 | 2.4644 | 1.5765 |
| Subcell viscosity | 16 | 2.6767e-11 | 2.2201e-13 | 3.8986e-13 | 4.7048e-13 |
| Parent viscosity | 8 | 5.8997 | 7.7277e-14 | 2.8043 | 1.7284 |
| Parent viscosity | 16 | 2.6775e-11 | 2.0161e-13 | 1.9546e-13 | 5.3013e-14 |
| Five-height vertex | 8 | 12.654 | 2.8537e-14 | 4.6898 | 3.6874 |
| Five-height vertex | 16 | 2.6112e-11 | 1.6282e-13 | 1.3937e-13 | 1.7472e-13 |
| Four-supported vertex | 8 | 12.417 | 1.2776e-13 | 4.6347 | 3.6232 |
| Four-supported vertex | 16 | 2.5977e-11 | 3.962e-13 | 2.3865e-13 | 1.3568e-13 |

At 16 cells/diameter every simulated skirt is below 3e-11 cm². At 8 cells/diameter the four-supported rule reduces the total simulated skirt area while slightly reducing overlap with both FreeLIFE and MooNMD. Smaller symmetric difference in this pair does not imply improved coverage. The [record](artifacts/leg_hysing/rt0_viscosity_vertex_skirt_coverage.json) also gives missed and extra area in cm² and the intersection-over-union ratio for every pair.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/compare_hysing_skirt_coverage.py "$ref" "$d/rt0_matched_specific_clock_subcells2_history_8.json" "$d/rt0_matched_specific_clock_subcells2_history_16.json" "$d/rt0_parent_viscosity_history_8.json" "$d/rt0_parent_viscosity_history_16.json" "$d/rt0_five_height_history_8.json" "$d/rt0_five_height_history_16.json" "$d/rt0_graph_vertices_history_8.json" "$d/rt0_graph_vertices_history_16.json" --identify-histories --check-against "$d/rt0_viscosity_vertex_skirt_coverage.json"
```
