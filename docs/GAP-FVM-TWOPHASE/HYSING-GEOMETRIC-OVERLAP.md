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

## Distance between terminal contours

At 3 s, measure the shortest Euclidean distance from each sampled point on one outline to any segment of the other. The solver outline includes every component of the cell-centred liquid-fraction 0.5 contour. Each reference uses its digitized traces with the same straight closing chords used for overlap. Segment midpoints are at most 0.5 mm apart; their contributions to the mean are weighted by arc length. For a source subsegment of length ℓ the maximum cannot exceed its midpoint distance plus ℓ/2, so the sampled maximum is within 0.25 mm of the continuous directed maximum for these polylines.

The last column puts the reference itself through exact cell averaging on the solver grid, then extracts its 0.5 contour. This measures how much the observation can shift a correctly located reference interface. The matched-grid control uses each group's own outline. All table entries are in millimetres. [Per-trace means, maximum-distance bounds, coordinates and source links](artifacts/leg_hysing/interface_distances.json)

| Cells per diameter | Reference | Mean reference to solver | Maximum reference to solver | Maximum solver to reference | Maximum reference to own grid contour |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 25.19 | 117.55 | 136.98 | 60.14 |
| 16 | FreeLIFE | 35.14 | 150.45 | 61.41 | 173.04 |
| 16 | MooNMD | 23.70 | 89.39 | 56.44 | 290.65 |
| 32 | TP2D | 12.53 | 72.91 | 39.47 | 43.68 |
| 32 | FreeLIFE | 35.70 | 150.65 | 23.00 | 69.64 |
| 32 | MooNMD | 32.97 | 150.91 | 14.76 | 103.61 |
| 64 | TP2D | 38.22 | 348.24 | 6.92 | 36.53 |
| 64 | FreeLIFE | 90.70 | 379.28 | 9.88 | 12.36 |
| 64 | MooNMD | 58.59 | 288.58 | 17.38 | 20.97 |

At 64 cells, the two TP2D satellite boundaries are on average 327.88 and 327.29 mm from the closest numerical interface. The corresponding means for their own grid-sampled contours are 0.64 and 0.68 mm. The main TP2D boundary has a mean distance of only 3.50 mm to the numerical interface. The reverse maximum, 6.92 mm over the entire numerical contour, illustrates why checking only the computed interface can miss the absent satellites.

The dotted line marks the 0.8125 m skirt cut in the overlay. Each panel shows the same physical coordinates.

![TP2D satellite locations and computed contours at 3 s](artifacts/leg_hysing/tp2d_satellite_distances.png)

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

## Gas within the terminal TP2D satellite outlines

At 64 cells per diameter, intersect the Youngs PLIC gas half-planes with the two digitized terminal satellite interiors. Each percentage divides the gas area inside one fixed outline by that outline's area. The left and right outlines cover 0.00104192 and 0.00104445 m². Applying the same reconstruction to TP2D's own cell averages recovers 98.52% and 98.78% of those areas. [Exact sampling times, areas and controls](artifacts/leg_hysing/tp2d_satellite_occupancy.json)

| Nominal time (s) | Sampled initial disk, left / right | Integrated initial disk, left / right |
|---:|---:|---:|
| 2.00 | 0.00% / 0.00% | 0.00% / 0.00% |
| 2.25 | 1.03% / 1.03% | 0.65% / 0.71% |
| 2.40 | 0.00% / 0.00% | 0.00% / 0.00% |
| 2.50 | 2.92% / 2.81% | 3.01% / 2.89% |
| 3.00 | 0.00% / 0.00% | 0.00% / 0.00% |

Neither initialization places gas inside either outline at 3 s. Before 3 s the outlines are fixed spatial probes. The published terminal positions supply no earlier satellite trajectory, so the small occupancies at 2.25 and 2.50 s cannot date a physical breakup.

## Case 1 terminal contour

The independent ZKR outline encloses 0.197552 m² at 3 s. The two physical simulations use the Case 1 density, viscosity and surface tension, the same sampled initial disk and Youngs PLIC geometry. Each advances to the scheduled comparison times 1, 1.5, 2, 2.5 and 3 s. The control integrates the ZKR outline onto the same grid and reconstructs it with Youngs. All Jaccard values use the full gas region. The dimensional symmetric difference counts both missing and excess gas area. [Areas, ratios and reference revision](artifacts/leg_hysing/case1_terminal_overlap.json) · [Case 1 trajectory errors](HYSING-SUBCELL-OBSERVABLES.md#case-1-against-two-independent-trajectories)

| Cells per diameter | Reference self-overlap | Donor overlap | Corrected overlap | Symmetric difference, donor / corrected (m²) |
|---:|---:|---:|---:|---:|
| 8 | 0.99307 | 0.75874 | 0.74753 | 0.054295 / 0.057181 |
| 16 | 0.99640 | 0.91626 | 0.93012 | 0.017242 / 0.014284 |
| 32 | 0.99776 | 0.97293 | 0.97554 | 0.005411 / 0.004882 |
| 64 | 0.99899 | 0.98350 | 0.98033 | 0.003277 / 0.003911 |

## Reproduce

Use the Lethe checkout at revision `156cc051038a296fb16897f1a942c54d6b3b44ba`. Set LETHE to its root. Run from TensorFVM with PyTorch, NumPy, SciPy and PyAMG installed.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for init in sampled integrated; do
  case "$init" in sampled) set -- ;; integrated) set -- --exact-disc ;; esac
  python scripts/verify_hysing_geometric_overlap.py "$LETHE" --satellite-occupancy --cpd 64 --times 2 2.25 2.4 2.5 3 "$@"
done
python scripts/verify_hysing_contour_distance.py "$LETHE" --cpd 16 32 64 --plot /tmp/tp2d-satellites.png
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --cpd 16 32 --pressure-preconditioner jacobi
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --reference-pairs
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --case 1 --reference-control --cpd 8 16 32 64
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --case 1 --cpd 8 16 32 64
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --case 1 --cpd 8 16 32 64 --flux-corrected-momentum
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --reference-control --cpd 16 32 64 128
python scripts/verify_hysing_geometric_overlap.py "$LETHE" --compare-initializations --cpd 64 --times 2 2.25 2.4 2.5 3
```
