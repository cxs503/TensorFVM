# Static equilibrium with four supported vertex curvatures

Use the Case 2 circle of radius 0.25 m, surface tension 1.96 N/m and zero gravity. A resting two-dimensional disc has a gas-minus-liquid jump of 7.84 Pa and zero fluid velocity. Run 40 steps of 0.25 ms with two pressure subcells per axis. Compare baseline five-height curvature against [four-supported vertex pressure](HYSING-GRAPH-VERTEX-JUMP.md) at three mesh spacings and four subcell centre offsets. Retain all samples, including a zero-surface-tension control. Pressure error is signed; speed is the largest absolute face velocity component across all 40 steps. Two runs reproduced the new record byte for byte.

| Cells/diameter | Offset (cells) | Baseline pressure error (%) | Vertex pressure error (%) | Baseline peak (mm/s) | Vertex peak (mm/s) |
|---:|---|---:|---:|---:|---:|
| 8 | (0, 0) | 3.57273 | 3.17424 | 0.03706 | 0.03998 |
| 8 | (0.25, 0.375) | 2.32898 | 2.38528 | 0.04641 | 0.04405 |
| 8 | (-0.25, 0.375) | 2.32898 | 2.38528 | 0.04641 | 0.04405 |
| 8 | (0.5, 0.5) | 2.10924 | 2.36717 | 0.04414 | 0.04887 |
| 16 | (0, 0) | 0.34951 | 0.33096 | 0.01107 | 0.01242 |
| 16 | (0.25, 0.375) | 0.33534 | 0.36610 | 0.02557 | 0.02481 |
| 16 | (-0.25, 0.375) | 0.33534 | 0.36610 | 0.02557 | 0.02481 |
| 16 | (0.5, 0.5) | 0.27478 | 0.31111 | 0.01718 | 0.01630 |
| 24 | (0, 0) | 0.13408 | 0.14305 | 0.00571 | 0.00539 |
| 24 | (0.25, 0.375) | 0.09626 | 0.10929 | 0.01392 | 0.01319 |
| 24 | (-0.25, 0.375) | 0.09626 | 0.10929 | 0.01392 | 0.01319 |
| 24 | (0.5, 0.5) | 0.13553 | 0.14831 | 0.00523 | 0.00508 |

[Complete histories](artifacts/leg_hysing/rt0_graph_vertices_resting_offsets.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_resting_disc_offsets.py --fourth-order-jump --graph-vertices --check-against "$d/rt0_graph_vertices_resting_offsets.json"
```
