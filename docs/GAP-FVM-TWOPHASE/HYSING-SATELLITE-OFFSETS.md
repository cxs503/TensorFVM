# Location and area of the two principal TP2D satellites

For each terminal field remove the largest gas contour, then select the largest remaining closed gas loop on each side of x = 0.5 m. Apply the same rule to the original FeatFlow polygons. Integrate each polygon by signed area and first moments about a local origin. Each pair below is left / right. Displacements subtract the original centroid, so positive x is to the right and positive y is upwards. Areas are measured on the numerical half-fraction contour relative to the original polygon. A dash means no detached gas loop on that side. The directional and reconstructed rows both use affine face velocities and retain opposed momentum transfers. The reconstructed rows also use limited slopes for the donor velocities. The centroids rows evaluate these slopes at phase-weighted donor locations. [Swept mass centroids](HYSING-SWEPT-MASS-CENTROIDS.md) [Data and source digests](artifacts/leg_hysing/featflow_satellite_offsets.json)

| Cells per diameter | Start (s) | Curvature | Transport | Horizontal offset (mm) | Vertical offset (mm) | Original area recovered (%) |
|---:|---:|---|---|---:|---:|---:|
| 16 | 1.5 | component_facet | affine | -32.09 / +32.17 | +30.69 / +30.74 | +90.43 / +90.83 |
| 16 | 1.5 | component_facet | directional | -31.63 / +31.71 | +26.43 / +26.47 | +69.68 / +69.99 |
| 16 | 1.5 | component_facet | reconstructed | -30.96 / +31.04 | +18.76 / +18.81 | +74.80 / +75.14 |
| 16 | 1.5 | component_facet | centroids | -31.84 / +31.92 | +27.63 / +27.67 | +73.45 / +73.78 |
| 16 | 2 | component_facet | centre | -22.99 / +23.08 | +43.51 / +43.56 | +215.82 / +216.78 |
| 32 | 0 | component_facet | centre | +31.00 / -30.91 | +6.96 / +7.00 | +34.98 / +35.14 |
| 32 | 1 | component_facet | centre | +19.84 / -19.78 | -27.66 / -27.81 | +22.18 / +22.12 |
| 32 | 1.5 | component_facet | centre | +21.17 / -21.65 | -24.61 / -22.69 | +26.58 / +28.79 |
| 32 | 1.5 | component_facet | affine | — / — | — / — | — / — |
| 32 | 1.5 | component_facet | directional | — / — | — / — | — / — |
| 32 | 1.5 | component_facet | reconstructed | — / — | — / — | — / — |
| 32 | 1.5 | component_facet | centroids | — / — | — / — | — / — |
| 32 | 1.5 | divergence | centre | — / — | — / — | — / — |
| 32 | 2 | component_facet | centre | +52.93 / -53.07 | -28.91 / -28.80 | +0.72 / +0.05 |
| 64 | 0 | component_facet | centre | +12.61 / -12.28 | -29.74 / -32.86 | +20.98 / +22.21 |
| 64 | 1 | component_facet | centre | +33.66 / -31.51 | -13.01 / -13.08 | +10.32 / +11.45 |
| 64 | 1.5 | component_facet | centre | +7.49 / -5.54 | -32.54 / -36.10 | +25.68 / +24.00 |
| 64 | 1.5 | component_facet | affine | +13.10 / -19.79 | -40.98 / -37.13 | +13.45 / +10.15 |
| 64 | 1.5 | component_facet | directional | +20.82 / -37.81 | -34.67 / -22.15 | +7.79 / +6.55 |
| 64 | 1.5 | component_facet | reconstructed | +13.59 / -14.02 | -29.63 / -35.33 | +15.77 / +16.01 |
| 64 | 1.5 | component_facet | centroids | +13.18 / -14.96 | -32.16 / -31.20 | +13.67 / +14.66 |
| 64 | 2 | component_facet | centre | -5.35 / +5.42 | -45.39 / -46.94 | +2.10 / +2.11 |

At 32 cells with the component curvature switch at 1.5 s and face-centre transport, the two satellites lie about 21–22 mm inward and 23–25 mm below their published positions. The computed areas are 26.6% and 28.8% of the original polygons. Sampling the original polygons into the same 32-cell grid before extracting their half-fraction contours gives area ratios of 32.6% and 35.3% for the numerical satellites, with inward offsets of 22.02 and 22.53 mm. Both comparisons are included in the data file. The TP2D reference polygons have areas 0.0011051 and 0.0011002 m². The [geometric overlap](HYSING-FEATFLOW.md) additionally measures how much gas lies inside each original polygon.

At 64 cells the face-centre run with the 1.5 s curvature switch has inward offsets of 7.49 and 5.54 mm. The vertical offsets are −32.54 and −36.10 mm, and the satellites contain 25.68% and 24.00% of the respective original polygon areas on the half-fraction contours.

## Reproduction

Set FEATFLOW to the pinned benchmark files. This command compares both terminal gas loops in a single simulation.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --cpd 32 --terminal-shape --implicit-viscosity --flux-corrected-momentum --breakup-curvature component_facet > /tmp/hysing-loops.json
python scripts/verify_hysing_featflow.py "$FEATFLOW" --satellite-offsets /tmp/hysing-loops.json
```
