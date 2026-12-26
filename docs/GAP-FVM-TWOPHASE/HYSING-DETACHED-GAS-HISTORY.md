# Detached gas area during Hysing Case 2 breakup

At 40 nominal observations per second from 2 to 3 s, split gas into the largest face-connected component, all smaller components, and gas below the threshold. Integrate the actual gas fraction in each cell. The last column applies the same threshold and connectivity to the original TP2D polygons projected onto the same grid at 3 s. This reference provides no time of breakup. First detection is an observed sample time. The peak uses the sum over all detached fragments at a single observation. [Complete budgets and centroids](artifacts/leg_hysing/connected_phase_history.json)

| Cells per diameter | Face velocity | Gas fraction floor | First detached sample (s) | Peak detached area (cm²) | Terminal detached area (cm²) | Projected TP2D terminal area (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | centre | 0.01 | 2.344 | 62.51 | 62.45 | 21.95 |
| 16 | centre | 0.1 | 2.344 | 62.45 | 62.45 | 20.48 |
| 16 | centre | 0.5 | 2.268 | 57.69 | 41.28 | 16.46 |
| 16 | affine | 0.01 | 2.394 | 45.30 | 45.29 | 21.95 |
| 16 | affine | 0.1 | 2.394 | 43.62 | 40.76 | 20.48 |
| 16 | affine | 0.5 | 2.293 | 33.00 | 29.47 | 16.46 |
| 32 | centre | 0.01 | 2.153 | 17.44 | 17.29 | 22.03 |
| 32 | centre | 0.1 | 2.254 | 16.44 | 15.25 | 21.38 |
| 32 | centre | 0.5 | 2.153 | 10.86 | 7.32 | 19.60 |
| 32 | affine | 0.01 | 2.126 | 8.39 | 8.39 | 22.03 |
| 32 | affine | 0.1 | 2.258 | 7.21 | 7.21 | 21.38 |
| 32 | affine | 0.5 | 2.302 | 3.89 | 0.00 | 19.60 |
| 64 | centre | 0.01 | 2.152 | 7.17 | 7.16 | 22.17 |
| 64 | centre | 0.1 | 2.152 | 7.09 | 6.83 | 21.99 |
| 64 | centre | 0.5 | 2.152 | 5.52 | 4.95 | 20.33 |
| 64 | affine | 0.01 | 2.103 | 4.70 | 4.70 | 22.17 |
| 64 | affine | 0.1 | 2.152 | 4.41 | 4.34 | 21.99 |
| 64 | affine | 0.5 | 2.202 | 3.34 | 2.70 | 20.33 |

At 32 cells and a 0.1 gas-fraction floor, the centre arm reaches 16.44 cm² of detached gas and ends at 15.25 cm². The affine arm reaches 7.21 cm² and ends there. Its half-fraction mask peaks at 3.89 cm² and has no detached component at 3 s. The smaller gas budget in the affine arm is already evident in its peak over the sampled interval.

Lowering the fraction threshold can connect a fragment to the parent via partially filled cells. A larger retained gas area therefore does not guarantee more gas is counted as detached. Each archived budget checks the sum of all three contributions, and the endpoint checks against the terminal inventory. [Component definitions and endpoint comparison](HYSING-CONNECTED-PHASE-INVENTORY.md)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_component_mass.py "$FEATFLOW" --cpd 16 32 64 --history-hz 40
python scripts/verify_hysing_component_mass.py "$FEATFLOW" --cpd 16 32 64 --history-hz 40 --linear-face-flux
```


## Reference sensitivity to observing thin connections on a grid

Each entry gives the number of connected components including the parent, followed by total detached gas area in cm². The original MooNMD shape has one continuous loop. At 64 and 128 cells, the half-fraction mask splits narrow connections into five components, while at 0.1 it retains one. At 64 cells, the same 0.1 mask gives TP2D 21.99 cm² and FreeLIFE 46.04 cm² of detached gas. These group-specific measurements explain why a single universal detached-area target is inappropriate. [Both connectivities, areas and source digests](artifacts/leg_hysing/reference_component_grids.json)

| Cells per diameter | Group | Native contours | Floor 0.01 | Floor 0.1 | Floor 0.5 |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 6 | 3 / 21.95 | 3 / 20.48 | 3 / 16.46 |
| 16 | FreeLIFE | 4 | 1 / 0.00 | 3 / 41.99 | 3 / 10.50 |
| 16 | MooNMD | 1 | 1 / 0.00 | 1 / 0.00 | 1 / 0.00 |
| 32 | TP2D | 6 | 4 / 22.03 | 3 / 21.38 | 3 / 19.60 |
| 32 | FreeLIFE | 4 | 3 / 46.53 | 3 / 45.59 | 3 / 31.20 |
| 32 | MooNMD | 1 | 1 / 0.00 | 3 / 18.81 | 3 / 8.64 |
| 64 | TP2D | 6 | 6 / 22.17 | 4 / 21.99 | 3 / 20.33 |
| 64 | FreeLIFE | 4 | 3 / 46.55 | 3 / 46.04 | 6 / 40.50 |
| 64 | MooNMD | 1 | 1 / 0.00 | 1 / 0.00 | 5 / 12.58 |
| 128 | TP2D | 6 | 6 / 22.19 | 4 / 22.02 | 3 / 21.08 |
| 128 | FreeLIFE | 4 | 3 / 46.56 | 3 / 46.33 | 5 / 42.64 |
| 128 | MooNMD | 1 | 1 / 0.00 | 1 / 0.00 | 5 / 16.95 |

```sh
PYTHONPATH=src python scripts/verify_hysing_component_mass.py "$FEATFLOW" --references-only --cpd 16 32 64 128
```
