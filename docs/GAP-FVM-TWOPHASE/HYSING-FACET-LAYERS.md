# Capillary curvature across thin layers

The optional `oriented_facet` model estimates curvature from changes in PLIC normals on a 5 × 5 patch. Each facet contributes its physical length multiplied by the square of its positive normal alignment with the nearest facet. This suppresses contamination by the opposite side of a thin liquid or gas layer. The original `facet_normal` fit uses facet length alone. Both fits revert to smoothed divergence when the patch has insufficient spread.

## Exact annular layers

A liquid annulus in a unit square has outer radius 0.25 and an off-centre position. Exact disk–cell intersections give the volume fractions. Compare signed curvature separately against +1/R on the outside and −1/r on the inside. For unit surface tension, the pressure increases by 1/R entering the liquid and by another 1/r entering the gas core. Compare the balanced face force with the discrete gradient of the exact cell-average pressure. The table reports relative RMS curvature errors and relative face-force L2 errors, in percent. The layer thickness in this matrix is held in cells, so its physical width changes with resolution. [Measurements](artifacts/leg_hysing/facet_layer_curvature.json)

| Grid | Thickness in cells | Outer RMS, original / oriented | Inner RMS, original / oriented | Force L2, original / oriented |
|---:|---:|---:|---:|---:|
| 32 | 2 | 182.30 / 3.44 | 248.70 / 4.58 | 210.98 / 18.55 |
| 32 | 3 | 102.02 / 2.21 | 149.26 / 2.11 | 120.58 / 2.09 |
| 32 | 4 | 5.30 / 2.21 | 36.71 / 3.95 | 25.76 / 3.11 |
| 64 | 2 | 426.85 / 4.38 | 496.36 / 5.22 | 436.27 / 18.59 |
| 64 | 3 | 255.07 / 1.79 | 304.32 / 2.61 | 253.42 / 2.07 |
| 64 | 4 | 23.78 / 1.79 | 27.17 / 2.52 | 45.71 / 1.99 |
| 128 | 2 | 916.99 / 5.60 | 983.23 / 5.77 | 894.52 / 18.79 |
| 128 | 3 | 559.95 / 1.87 | 610.02 / 2.36 | 528.13 / 1.96 |
| 128 | 4 | 49.81 / 1.87 | 74.72 / 2.21 | 94.13 / 1.86 |

## Hysing Case 2

Switching the curvature at 1.5 s on the 32-cell grid changes the maximum circularity error against the three original groups at 2.4 s from 0.25302 with the original facet fit to 0.21326 with directional weighting. At 3 s the corresponding errors are 0.38701 and 0.31784. On the 16-cell grid the 3 s error grows from 0.17158 to 0.22040. The two-grid comparison does not establish convergence of the coupled solution. [Original histories and reproduction commands](HYSING-FEATFLOW.md)

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_facet_layer_curvature.py
```
