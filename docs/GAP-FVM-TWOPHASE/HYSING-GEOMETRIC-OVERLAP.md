# Geometric overlap in Hysing Case 2

At 3 s, refinement from 16 to 32 cells per initial diameter increases whole-bubble agreement with each independent contour. The lower skirt still misses TP2D and overlaps only a small part of the FreeLIFE and MooNMD skirt. The three digitized references give different breakup shapes. Each comparison uses the same physical cutoff at y = 0.8125 m and the chord closures documented in [contour sampling](HYSING-SAMPLED-CONTOURS.md).

| Cells per diameter | Reference | Whole geometric Jaccard | Skirt cell-average Jaccard | Skirt geometric Jaccard |
|---:|---|---:|---:|---:|
| 16 | TP2D | 0.81861 | 0.02364 | < 1e-12 |
| 16 | FreeLIFE | 0.78752 | 0.10718 | 0.00262 |
| 16 | MooNMD | 0.81311 | 0.21190 | 0.05799 |
| 32 | TP2D | 0.94722 | 0.00002 | < 1e-12 |
| 32 | FreeLIFE | 0.89781 | 0.04382 | 0.01961 |
| 32 | MooNMD | 0.94274 | 0.19548 | 0.13734 |

The Youngs PLIC cut places gas on one side of a line in each mixed cell. The reference polygon union is split into horizontal trapezoids at vertices, line crossings and grid faces. Intersecting each trapezoid with the gas half-plane gives the common area I. For gas areas A and B, Jaccard is I/(A+B−I), and the symmetric difference is A+B−2I in m². Using the smaller gas fraction in each cell gives an upper bound on I. Regression cases include crossed and opposite half-cells, overlapping polygons and an analytical triangle intersection. [Machine-readable areas and pinned reference links](artifacts/leg_hysing/geometric_reference_overlap.json)

The flux-corrected momentum variant has also been compared against all three terminal contours using this same integration. [Momentum transport and Hysing terminal shape](CAPILLARY-MOMENTUM-TRANSPORT.md#hysing-case-2-terminal-shape)

## Disagreement between the independent contours

For each pair, integrate the union of both sets of digitized polygons and recover the common area by inclusion-exclusion. Grid faces split the integration intervals without approximating the polygon boundaries.

| Pair | Whole geometric Jaccard | Skirt geometric Jaccard | Common skirt area (m²) |
|---|---:|---:|---:|
| TP2D / FreeLIFE | 0.92446 | 0.16273 | 0.00103524 |
| TP2D / MooNMD | 0.93591 | < 1e-12 | < 1e-16 |
| FreeLIFE / MooNMD | 0.89754 | 0.05205 | 0.00039804 |

No two independent skirt contours overlap by more than 0.163 on this measure. Absolute agreement of the solver with all three skirts cannot be required simultaneously. Compare each group separately and retain the dimensional areas alongside the ratios. [Reference pair areas](artifacts/leg_hysing/geometric_reference_pairs.json)

## Reconstruction control

Each reference was integrated onto each grid, reconstructed from its exact cell averages, then intersected with its own digitized contour. Entries are skirt geometric Jaccard for Youngs / ELVIRA. Each cell-average Jaccard is one by construction.

| Cells per diameter | TP2D | FreeLIFE | MooNMD |
|---:|---:|---:|---:|
| 16 | 0.7192 / 0.6416 | 0.4604 / 0.4410 | 0.3235 / 0.3037 |
| 32 | 0.9354 / 0.8893 | 0.7213 / 0.7347 | 0.7184 / 0.6909 |
| 64 | 0.9734 / 0.9695 | 0.8804 / 0.8936 | 0.9342 / 0.9524 |
| 128 | 0.9883 / 0.9872 | 0.9727 / 0.9755 | 0.9914 / 0.9917 |

At 32 cells all three Youngs self-comparisons exceed 0.71. On this mesh the representation of the supplied contours alone cannot account for the measured solver discrepancy. The self-comparison measures reconstruction error for those particular shapes. It does not quantify uncertainty in digitization or establish a physical pass threshold. [Control data](artifacts/leg_hysing/geometric_reference_control.json)

## Initial disk sensitivity

At 64 cells per diameter and 2.00 s, the sampled and analytically integrated disks each have one observed gas loop. Intersecting their PLIC gas regions gives whole-domain Jaccard 0.99877 and skirt Jaccard 0.99717. The whole-domain symmetric difference is 0.00024086 m². At nominal 2.25 s each initializer still gives a single loop. Whole-domain Jaccard is 0.99843 and skirt Jaccard is 0.98968. The accepted step times differ by 0.00000212 s. These paired states test initialization sensitivity before breakup. The independent contour comparisons above are at 3.00 s. [Paired states](artifacts/leg_hysing/geometric_initialization_64.json)

The table follows the retreat of gas through the fixed skirt cut. Paired values give sampled / integrated initialization. The equivalent number of full cells is the gas area divided by cell area. For gas fractions g, the effective number of occupied cells is (Σg)²/Σg². It equals the actual number for equal nonzero fractions and weights concentrated gas more strongly.

| Nominal time (s) | Whole / skirt Jaccard | Skirt symmetric difference (m²) | Equivalent full cells | Effective occupied cells | Maximum gas fraction |
|---:|---:|---:|---:|---:|---:|
| 2.00 | 0.99877 / 0.99717 | 0.00009605 | 554.58 / 556.09 | 578.21 / 579.82 | 1 / 1 |
| 2.25 | 0.99843 / 0.98968 | 0.00008886 | 140.06 / 140.69 | 151.58 / 152.18 | 1 / 1 |
| 2.40 | 0.99841 / 0.92740 | 0.00006384 | 13.78 / 13.99 | 18.56 / 18.79 | 1 / 1 |
| 2.50 | 0.99832 / 0.48871 | 0.00006035 | 1.43 / 1.45 | 9.39 / 8.24 | 0.234 / 0.285 |
| 3.00 | 0.99762 / 0.05187 | 0.00012965 | 1.17 / 1.18 | 3.61 / 6.13 | 0.432 / 0.301 |

At 2.50 s both observed main contours lie entirely above the fixed cut. Neither run has a majority-gas cell below it. The skirt Jaccard falls as the remaining area shrinks, while the absolute symmetric difference also decreases. This distinction matters when using an overlap ratio to evaluate the onset of breakup.

At 3 s the two initializers retain similar total skirt areas, 0.00007165 and 0.00007218 m². Only 0.00000709 m² is shared geometrically. Neither initializer produces a detached half-fraction contour. The three independent terminal comparisons and the 32-to-64 flux budgets are in the [fine-grid drainage report](HYSING-LATE-DRAINAGE.md).

## Reproduce

Use the Lethe checkout at revision `156cc051038a296fb16897f1a942c54d6b3b44ba`. Set LETHE to its root. Run from TensorFVM with PyTorch, NumPy, SciPy and PyAMG installed.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --cpd 16 32 --pressure-preconditioner jacobi
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --reference-pairs
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --reference-control --cpd 16 32 64 128
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --compare-initializations --cpd 64 --times 2 2.25 2.4 2.5 3
```
