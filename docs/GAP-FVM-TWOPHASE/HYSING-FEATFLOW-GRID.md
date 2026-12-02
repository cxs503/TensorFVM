# Hysing terminal circularity on the observation grid

The original FeatFlow segment files supply a known interface for each group and case. Integrate their polygon interiors over each finite-volume cell and extract the cell-centred half-fraction contour with the solver's usual diagnostic. Circularity is calculated as `2 sqrt(π A) / P` using the gas area A and total interface length P. Every disconnected component contributes to the polygon perimeter. This control involves no time integration.

The signed biases are the grid circularity minus the polygon circularity at the indicated cells per parent diameter. The source history and polygon columns are independent readings at the terminal time. The last column counts the grid contours and original polygons at 64 cells per diameter. [Machine-readable measurements](artifacts/leg_hysing/featflow_grid_observations.json)

| Case | Group | History at 3 s | Polygon | Bias at 16 | Bias at 32 | Bias at 64 | Bias at 128 | Contours at 64 / original |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | TP2D | 0.92065 | 0.92064 | +0.00023 | -0.00160 | -0.00244 | -0.00198 | 1 / 1 |
| 1 | FreeLIFE | 0.92016 | 0.92015 | -0.00005 | -0.00190 | -0.00221 | -0.00196 | 1 / 1 |
| 1 | MooNMD | 0.92071 | 0.92078 | +0.00027 | -0.00148 | -0.00242 | -0.00203 | 1 / 1 |
| 2 | TP2D | 0.71462 | 0.71462 | +0.07486 | +0.03028 | +0.01915 | +0.01380 | 3 / 6 |
| 2 | FreeLIFE | 0.46471 | 0.46440 | +0.39924 | +0.09943 | +0.03520 | +0.01260 | 5 / 4 |
| 2 | MooNMD | 0.51437 | 0.51432 | +0.31551 | +0.22536 | +0.08440 | +0.00874 | 3 / 1 |

At 64 cells per diameter the Case 2 TP2D reference retains three of six loops after cell averaging and contour extraction. A continuous MooNMD interface yields three measured loops. Thin connections can disappear under this measurement. The same mesh resolves the single Case 1 interface for all three groups with a circularity bias below 0.0025 in magnitude.

The 64-cell Case 2 donor solution has circularity 0.84409 and one measured contour at 3 s. Comparing that value with the original shapes observed on the identical grid leaves signed differences of +0.11032 (TP2D), +0.34450 (FreeLIFE) and +0.24538 (MooNMD). Thus a substantial terminal deformation error remains after applying the same observation procedure. Only the terminal shapes are available for this control. [Solver snapshots and reference histories](artifacts/leg_hysing/featflow_validation.json)

## Reference-grid refinement

At 512 cells per diameter, exact cell averaging and half-fraction extraction recover five of the six original TP2D loops in Case 2. The FreeLIFE and MooNMD contour counts agree with the original shapes at 256 and 512. Their circularity biases at 512 are +0.00148 and −0.00077, respectively.

| Case | Group | Bias at 256 | Grid / original loops | Bias at 512 | Grid / original loops |
|---:|---|---:|---:|---:|---:|
| 1 | TP2D | -0.00222 | 1 / 1 | -0.00215 | 1 / 1 |
| 1 | FreeLIFE | -0.00214 | 1 / 1 | -0.00223 | 1 / 1 |
| 1 | MooNMD | -0.00210 | 1 / 1 | -0.00219 | 1 / 1 |
| 2 | TP2D | +0.00934 | 4 / 6 | +0.00419 | 5 / 6 |
| 2 | FreeLIFE | +0.00419 | 4 / 4 | +0.00148 | 4 / 4 |
| 2 | MooNMD | -0.00064 | 1 / 1 | -0.00077 | 1 / 1 |

## Reproduction

Use the pinned source directory in the [original data comparison](HYSING-FEATFLOW.md).

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for c in 1 2; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --reference-grid-case "$c" --cpd 16 32 64 128 256 512
done
```
