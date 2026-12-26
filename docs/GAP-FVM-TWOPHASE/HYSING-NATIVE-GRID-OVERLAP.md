# Intersect the native fine and coarse interfaces

The Hysing Case 2 replay reconstructs each coarse interface from its transported liquid fractions. Restricting fine liquid fractions before reconstructing their geometry loses their original arrangement. The native measurement reconstructs the fine planes on their own stencil, expresses the coarse plane in each fine cell and integrates the geometric intersection there. Summing child areas gives the common gas area. In both measurements the individual gas volumes are identical.

An independent polygon reference clips each child square to the fine gas half-plane, lifts its vertices to parent coordinates, clips against the coarse plane and evaluates area by the shoelace formula. Across four grid ratios and 252 parent cells, the maximum discrepancy is 4.45e-16 parent-cell areas or smaller. A separate test places fine and coarse gas on opposite halves of an otherwise identical parent. The native intersection is zero while the restricted reconstruction gives one half.

The three evolving cases use the bicubic half-face run, exact initial disk and accepted fine trajectory from the [paired transport case](HYSING-HALF-FACE-TRANSPORT.md). The 64-cell replay starts at the saved first step at or after 2.4 s. At 2.5 s its fine fractions, both MAC velocity components and pressure reproduce the archived from-rest checkpoint bit for bit. Both grids cover the same domain. The skirt lies below 0.8125 m. The numerical reference is the contemporaneous fine PLIC field. Published contour errors are reported in the [physical benchmark](HYSING-FULL-BREAKUP-GRIDS.md).

| Fine cells/diameter | Region | Restricted Jaccard | Native Jaccard | Restricted symmetric difference (cm²) | Native symmetric difference (cm²) |
|---:|---|---:|---:|---:|---:|
| 16 | full | 0.969503 | 0.952659 | 60.8080 | 95.2081 |
| 16 | skirt | 0.705431 | 0.596445 | 27.3104 | 39.9691 |
| 32 | full | 0.986307 | 0.981024 | 27.0718 | 37.6172 |
| 32 | skirt | 0.193839 | 0.020915 | 13.5310 | 19.2170 |
| 64 | full | 0.997166 | 0.996502 | 5.5716 | 6.8808 |
| 64 | skirt | 0.000000 | 0.000000 | 2.9375 | 2.9375 |

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_nested_overlap.py
for n in 16 32 64; do
  python scripts/verify_hysing_restricted_transport.py --cpd "$n" --exact-disc --split-error --spline-velocity --native-overlap
done
python -m pytest -q tests/test_vof_plic_interface.py tests/test_hysing_restricted_transport.py
```

[Intersection areas, unions and polygon controls](artifacts/leg_hysing/native_grid_skirt_overlap.json)

## Preserve the fine gas inventory and vary the coarse geometry

Use the exact-disk 64 cells/diameter Case 2 state at 2.5 s (39,588 accepted steps). Restrict liquid volume conservatively to three parent grids. For the fourth reconstruction also restrict the two centred first moments of the fine PLIC gas polygons. In parent coordinates each fine-cell moment is scaled by the child width and translated by the occupied area times its centre offset, then area-averaged across the block. These moments orient a volume-preserving single plane in each parent. The fine trajectory supplies extra subcell information for this diagnostic. It measures the shape recoverable from a snapshot, independently of time advancement on the parent grid.

| Parent cells/diameter | Parent plane | Whole-field Jaccard | Skirt Jaccard | Skirt symmetric difference (cm²) |
|---:|---|---:|---:|---:|
| 32 | youngs | 0.997761 | 0.030711 | 1.66784 |
| 32 | elvira | 0.997643 | 0.029000 | 1.67356 |
| 32 | lvira | 0.997567 | 0.012767 | 1.72882 |
| 32 | moment_aligned | 0.998718 | 0.065670 | 1.55495 |
| 16 | youngs | 0.994616 | 0.000000 | 1.77353 |
| 16 | elvira | 0.995356 | 0.000000 | 1.77353 |
| 16 | lvira | 0.995764 | 0.000000 | 1.77353 |
| 16 | moment_aligned | 0.996995 | 0.057422 | 1.58091 |
| 8 | youngs | 0.984452 | 0.001954 | 1.76661 |
| 8 | elvira | 0.985242 | 0.001963 | 1.76658 |
| 8 | lvira | 0.986764 | 0.001954 | 1.76662 |
| 8 | moment_aligned | 0.992641 | 0.002159 | 1.76589 |

In every row the grid-fraction Jaccard is one. All reconstructions reproduce the area inventory exactly to floating-point precision. The native geometric score can still approach zero in the thin skirt. The magnitude of that region is small, so the whole-field score alone gives little indication of its shape.

```sh
PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_native_restriction.py --cpd 64 --factors 2 4 8
```

## Can two parallel faces represent this skirt?

Use the same 64-cell snapshot, fractions and restricted first moments. Fit a gas strip between two parallel lines from its area and its first moment along a prescribed normal. Intersect each of its two half-planes with the native fine PLIC geometry and take the area difference. An independent polygon walk clips 60 oblique parent bands against child gas polygons on three refinement ratios. The maximum error is 1.34e-15 parent-cell areas or smaller.

| Parent cells/diameter | Band normal | Whole-field Jaccard | Skirt Jaccard |
|---:|---|---:|---:|
| 32 | band_x | 0.965039 | 0.176557 |
| 32 | band_y | 0.972954 | 0.267737 |
| 32 | band_youngs | 0.997753 | 0.119322 |
| 32 | band_moment_aligned | 0.998451 | 0.120287 |
| 16 | band_x | 0.929427 | 0.081217 |
| 16 | band_y | 0.947989 | 0.121413 |
| 16 | band_youngs | 0.994159 | 0.081184 |
| 16 | band_moment_aligned | 0.996659 | 0.055677 |
| 8 | band_x | 0.873220 | 0.000026 |
| 8 | band_y | 0.901202 | 0.000000 |
| 8 | band_youngs | 0.982265 | 0.000000 |
| 8 | band_moment_aligned | 0.992216 | 0.002275 |

The fixed x and y normals test orientation sensitivity. Youngs uses coarse fractions, while the moment-aligned normal also uses the supplied coarse first moment vector. At 32 parent cells/diameter a horizontal strip (y-normal) gives a skirt Jaccard of 0.268, but reduces whole-field overlap to 0.973 from the single moment-aligned plane's 0.999. At 8 parent cells/diameter it recovers virtually no skirt overlap. The fixed orientation gives a local diagnostic and has no uniform accuracy advantage across this snapshot.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_nested_band.py
python scripts/verify_hysing_native_restriction.py --cpd 64 --factors 2 4 8 --compare-bands
```

[Three polygon controls and twenty-four fixed-volume reconstructions](artifacts/leg_hysing/native_band_snapshot.json)

## Estimate band direction from neighbouring centroids

Within a 3 × 3 parent stencil compute the occupied centroid of each nonempty cell from its area and centred first moments. Express those centroids in the central cell's coordinate system. Weight their covariance by occupied area. The normal to the principal direction supplies the two-face band orientation; a directionally degenerate stencil uses the moment-aligned fallback. The fit uses coarse-cell data. For this test those data were conservatively restricted from the native 64-cell fine snapshot at 2.5 s.

Independently clip straight strips at five angles and two offsets into a 17 × 17 grid. Check interior mixed cells against the exact normal, allowing either sign. All 851 cells have a resolved direction. At strip widths 0.125, 0.5 and 1 cell, worst absolute angle errors are 0.0564°, 0.646° and 5.717° respectively. Finite-width strips can have boundary-cell centroids displaced from the centreline.

| Parent cells/diameter | Full Jaccard | Skirt Jaccard | Skirt Jaccard with Youngs band direction |
|---:|---:|---:|---:|
| 32 | 0.996045 | 0.243875 | 0.119322 |
| 16 | 0.990629 | 0.103017 | 0.081184 |
| 8 | 0.978325 | 0.036929 | 0.000000 |

At 32 parent cells per diameter, the centroid fit improves skirt overlap and slightly reduces the full-field score relative to the Youngs band. This fixed-volume comparison measures geometry at a single time. Evolving transport also requires coarse moments throughout the time history.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_centroid_direction.py
python scripts/verify_hysing_native_restriction.py --cpd 64 --factors 2 4 8 --compare-bands
```

[Thirty straight strips, three Hysing fits and their matched directional controls](artifacts/leg_hysing/centroid_band_direction.json)
