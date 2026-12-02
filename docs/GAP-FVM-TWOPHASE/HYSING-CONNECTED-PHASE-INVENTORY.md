# Gas inventory across Hysing component thresholds

Group connected cells whose gas fraction meets a stated minimum. Accumulate the actual gas volume in each group. Use the reconstructed gas first moments for each group's centroid. The excluded gas plus the retained component volumes sums to total gas. The largest component is the parent. Compare the largest other component on each side with the original TP2D satellite area. Repeat the same operation on cell averages integrated from the original polygons. Four-neighbour connectivity uses shared faces, and eight-neighbour connectivity also includes corner contact. The table shows four-neighbour results. [All six thresholds, both connectivities and matched-grid results](artifacts/leg_hysing/connected_phase_inventory.json)

| Cells per diameter | Face velocity | Minimum gas fraction | Components including parent | Left area / original (%) | Right area / original (%) |
|---:|---|---:|---:|---:|---:|
| 16 | centre | 0.01 | 3 | 282.55 | 283.81 |
| 16 | centre | 0.1 | 3 | 282.55 | 283.81 |
| 16 | centre | 0.5 | 3 | 186.75 | 187.59 |
| 16 | affine | 0.01 | 3 | 204.91 | 205.83 |
| 16 | affine | 0.1 | 3 | 184.42 | 185.25 |
| 16 | affine | 0.5 | 3 | 133.34 | 133.93 |
| 32 | centre | 0.01 | 8 | 54.76 | 54.84 |
| 32 | centre | 0.1 | 9 | 53.10 | 51.00 |
| 32 | centre | 0.5 | 3 | 32.92 | 33.47 |
| 32 | affine | 0.01 | 11 | 22.75 | 22.85 |
| 32 | affine | 0.1 | 7 | 22.75 | 22.85 |
| 32 | affine | 0.5 | 1 | — | — |
| 64 | centre | 0.01 | 8 | 30.99 | 31.20 |
| 64 | centre | 0.1 | 5 | 30.13 | 29.81 |
| 64 | centre | 0.5 | 3 | 24.28 | 20.58 |
| 64 | affine | 0.01 | 11 | 19.77 | 19.90 |
| 64 | affine | 0.1 | 4 | 19.25 | 19.46 |
| 64 | affine | 0.5 | 3 | 12.83 | 11.69 |

At 32 cells with affine transport the half-fraction contour has only the parent at 3 s. At a gas-fraction floor of 0.1 the largest other connected cell sets contain about 23% of each reference satellite's area. With face-centre transport, the corresponding volumes reach 53% and 51%. A component below the half-fraction contour threshold is detectable in the volume field. Lowering the threshold also changes which peripheral cells touch each other. The centroids and reference-region overlaps are needed to assess spatial accuracy. [Per-step flux balance](HYSING-DETACHED-GAS-BALANCE.md) · [Reconstructed face contacts](HYSING-PLIC-FACE-CONTACTS.md) · [Time history of detached gas](HYSING-DETACHED-GAS-HISTORY.md) · [Terminal offsets](HYSING-SATELLITE-OFFSETS.md) · [Exact polygon overlaps](HYSING-FEATFLOW.md)

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_component_mass.py "$FEATFLOW" --cpd 16 32 64
python scripts/verify_hysing_component_mass.py "$FEATFLOW" --cpd 16 32 64 --linear-face-flux
```
