# Accepted-window balances of gas below the Case 2 skirt height

Replay both pressure-jump rules at 8 and 16 cells per diameter using each archived three-second clock. Track the gas inventory in thirteen 1/16 m horizontal bands ending at 13/16 m. Sum upgoing and downgoing face transfers separately. In each quarter-second window check the change in each band against incoming minus outgoing face transport, including compression and bounding terms. The absolute closure tolerance is 1e-12 m². Window endpoints are accepted steps on or just after the indicated times. Independently check the final gas area against each of the three original contour comparisons.

| Cells/diameter | Vertex rule | Gas at 1.5 s (cm²) | 2 s | 2.5 s | 3 s |
|---:|---|---:|---:|---:|---:|
| 8 | five_height | 1070.26 | 369.944 | 38.8902 | 12.6539 |
| 8 | graph_vertices | 1069 | 368.569 | 38.4222 | 12.4168 |
| 16 | five_height | 1098.84 | 415.365 | 41.2458 | 2.60989e-11 |
| 16 | graph_vertices | 1095.96 | 412.038 | 39.6747 | 2.59634e-11 |

[rt0_five_height_skirt_transfers_8](artifacts/leg_hysing/rt0_five_height_skirt_transfers_8.json) · [rt0_graph_vertices_skirt_transfers_8](artifacts/leg_hysing/rt0_graph_vertices_skirt_transfers_8.json) · [rt0_five_height_skirt_transfers_16](artifacts/leg_hysing/rt0_five_height_skirt_transfers_16.json) · [rt0_graph_vertices_skirt_transfers_16](artifacts/leg_hysing/rt0_graph_vertices_skirt_transfers_16.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_five_height_history_8.json" --check-against "$d/rt0_five_height_skirt_transfers_8.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_graph_vertices_history_8.json" --check-against "$d/rt0_graph_vertices_skirt_transfers_8.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_five_height_history_16.json" --check-against "$d/rt0_five_height_skirt_transfers_16.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/rt0_graph_vertices_history_16.json" --check-against "$d/rt0_graph_vertices_skirt_transfers_16.json"
```
