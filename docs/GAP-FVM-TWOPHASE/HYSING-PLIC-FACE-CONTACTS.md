# Gas connectivity through reconstructed face apertures

For each face shared by two cells, intersect the intervals occupied by gas in the two Youngs PLIC planes. The length of the common interval divided by face length ranges from zero to one. Gas cells form a graph with an edge where the common length exceeds a specified floor. Sum actual cell gas areas over each connected component. The largest component is the parent. A cell gas fraction of at most 1e-12 is assigned to the separately reported excluded area. This diagnostic can retain dilute gas and sever a link between two mixed cells when their open intervals are disjoint.

An independent pair of linear programs finds the smallest and largest feasible point on each common face for 192 oblique plane pairs. All computed aperture lengths agree at double precision. Analytic tests include grazing contact, disjoint intervals, partial overlap, pure cells, both axes and diagonal components. [Controls and measured values at four contact floors](artifacts/leg_hysing/plic_connected_gas.json)

## Terminal reference shapes on matched grids

The contact floor in both tables is 1e-8 of a face length. The counts include small fragments. The reference rows first project each original shape to cell averages and then reconstruct one local plane per mixed cell. Narrow connections are particularly sensitive to this operation. For example, MooNMD supplies one native contour. At 64 cells per diameter its projected reconstruction assigns about 30.8 cm² to disconnected gas. At 128 cells this measure is below 0.01 cm². TP2D yields about 22 cm² at both resolutions. [Source shapes and units](HYSING-FEATFLOW.md)

| Cells per diameter | Group | Native loops | Reconstructed components | Detached area (cm²) |
|---:|---|---:|---:|---:|
| 16 | TP2D | 6 | 9 | 23.78231 |
| 16 | FreeLIFE | 4 | 17 | 77.42878 |
| 16 | MooNMD | 1 | 19 | 34.59833 |
| 32 | TP2D | 6 | 8 | 22.20214 |
| 32 | FreeLIFE | 4 | 25 | 65.83141 |
| 32 | MooNMD | 1 | 23 | 31.78939 |
| 64 | TP2D | 6 | 10 | 22.48386 |
| 64 | FreeLIFE | 4 | 25 | 47.68793 |
| 64 | MooNMD | 1 | 25 | 30.79506 |
| 128 | TP2D | 6 | 10 | 22.25867 |
| 128 | FreeLIFE | 4 | 17 | 46.64413 |
| 128 | MooNMD | 1 | 3 | 0.00000 |

## Numerical terminal gas

| Cells per diameter | Face velocity | Reconstructed components | Detached area (cm²) |
|---:|---|---:|---:|
| 16 | centre | 15 | 73.210 |
| 16 | affine | 13 | 49.167 |
| 32 | centre | 19 | 18.388 |
| 32 | affine | 17 | 8.736 |
| 64 | centre | 26 | 7.363 |
| 64 | affine | 18 | 4.749 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_plic_components.py --plane-control
python scripts/verify_hysing_plic_components.py "$FEATFLOW" --references-only --cpd 16 32 64 128
python scripts/verify_hysing_plic_components.py "$FEATFLOW" --cpd 16 32 64
python scripts/verify_hysing_plic_components.py "$FEATFLOW" --cpd 16 32 64 --linear-face-flux
```
