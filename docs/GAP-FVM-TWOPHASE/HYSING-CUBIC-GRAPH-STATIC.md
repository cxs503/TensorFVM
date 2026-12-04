# Static equilibrium with tangential cubic vertex curvature

Use the Case 2 circle of radius 0.25 m, surface tension 1.96 N/m and zero gravity. A resting two-dimensional disc has a gas-minus-liquid jump of 7.84 Pa and zero fluid velocity. Run 40 steps of 0.25 ms with two pressure subcells per axis. Compare four-supported vertex pressure against [tangential cubic interpolation](HYSING-CUBIC-GRAPH-VERTICES.md) at three mesh spacings and four subcell centre offsets. Retain all samples, including a zero-surface-tension control. Pressure error is signed; speed is the largest absolute face velocity component across all 40 steps. Two runs reproduced the new record byte for byte.

| Cells/diameter | Offset (cells) | Baseline pressure error (%) | Vertex pressure error (%) | Baseline peak (mm/s) | Vertex peak (mm/s) |
|---:|---|---:|---:|---:|---:|
| 8 | (0, 0) | 3.17424 | 3.10518 | 0.03998 | 0.04036 |
| 8 | (0.25, 0.375) | 2.38528 | 2.35195 | 0.04405 | 0.04424 |
| 8 | (-0.25, 0.375) | 2.38528 | 2.35195 | 0.04405 | 0.04424 |
| 8 | (0.5, 0.5) | 2.36717 | 2.32146 | 0.04887 | 0.05057 |
| 16 | (0, 0) | 0.33096 | 0.32187 | 0.01242 | 0.01251 |
| 16 | (0.25, 0.375) | 0.36610 | 0.36125 | 0.02481 | 0.02485 |
| 16 | (-0.25, 0.375) | 0.36610 | 0.36125 | 0.02481 | 0.02485 |
| 16 | (0.5, 0.5) | 0.31111 | 0.30673 | 0.01630 | 0.01634 |
| 24 | (0, 0) | 0.14305 | 0.14159 | 0.00539 | 0.00538 |
| 24 | (0.25, 0.375) | 0.10929 | 0.10703 | 0.01319 | 0.01322 |
| 24 | (-0.25, 0.375) | 0.10929 | 0.10703 | 0.01319 | 0.01322 |
| 24 | (0.5, 0.5) | 0.14831 | 0.14660 | 0.00508 | 0.00510 |

[Complete histories](artifacts/leg_hysing/rt0_cubic_graph_resting_offsets.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_resting_disc_offsets.py --fourth-order-jump --cubic-graph-vertices --check-against "$d/rt0_cubic_graph_resting_offsets.json"
```
