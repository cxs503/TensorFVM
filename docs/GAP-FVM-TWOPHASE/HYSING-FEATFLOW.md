# Hysing against the original FeatFlow benchmark files

For each case use the finest file supplied by each research group. TP2D uses levels 7 and 8 in Cases 1 and 2, FreeLIFE level 3 and MooNMD level 4. The 12 history and shape files are byte-identical in the pinned FeatFlow benchmark site and the TU Darmstadt BoSSS example. Their SHA-256 digests are archived with the results. The files carry the original groups' numerical reference solutions in SI units. The two repositories distribute the same data. [Benchmark file formats](https://github.com/rmuenste/ff-angular/blob/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/app/components/benchmark-2d-rising-bubble/benchmark-2d-rising-bubble.component.html) · [FeatFlow files](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2) · [BoSSS copy](https://github.com/FDYdarmstadt/BoSSS/tree/e08bdef0f8ca325840579141d017488f1de6c155/examples/RisingBubble/Featflow_referenceData) · [Benchmark paper](https://doi.org/10.1002/fld.1934)

The [terminal grid observation control](HYSING-FEATFLOW-GRID.md) quantifies how cell averaging and half-fraction contour extraction affect each original reference shape.

## Dimensional reference values

Read each velocity peak and circularity minimum on the native time grid through 3 s, including an interpolated sample at exactly 3 s where needed. Case 2 has an early and a late rise-speed maximum, tabulated in the windows [0, 1.5] and [1.5, 3] s. Parentheses give the time in seconds. The rows column counts every record in the source file, including those beyond 3 s. The MooNMD area column is zero and is excluded from area comparisons. [Exact reference quantities, source digests and solver measurements](artifacts/leg_hysing/featflow_validation.json)

| Case | Group | Source rows | Peak speed (m/s) and time | Minimum circularity and time | Height at 3 s (m) |
|---:|---|---:|---|---|---:|
| 1 | TP2D | 15361 | 0.24170 (0.921) | 0.90125 (1.904) | 1.08132 |
| 1 | FreeLIFE | 960 | 0.24210 (0.931) | 0.90110 (1.875) | 1.07987 |
| 1 | MooNMD | 2102 | 0.24166 (0.924) | 0.90125 (1.900) | 1.08175 |
| 2 | TP2D | 30723 | 0.25240 (0.733) / 0.24341 (2.071) | 0.58687 (2.400) | 1.13803 |
| 2 | FreeLIFE | 960 | 0.25143 (0.728) / 0.24402 (1.984) | 0.46471 (3.000) | 1.12492 |
| 2 | MooNMD | 800 | 0.25022 (0.732) / 0.23933 (2.060) | 0.51437 (3.000) | 1.13770 |

## Terminal shape and digitization

Join each pair of endpoint rows to form one segment. Trace the two neighbours at each vertex until the component closes. Original Case 2 files contain six loops for TP2D, four for FreeLIFE and one for MooNMD. The corresponding Lethe digitizations contain three, three and one. The three smallest TP2D components enclose approximately 9.60 × 10⁻⁶, 3.05 × 10⁻⁶ and 2.11 × 10⁻⁶ m². The two larger satellites enclose 0.001105 and 0.001100 m². Below the fixed y = 0.8125 m cut, original and digitized shapes have Jaccard overlaps of 0.93409, 0.83036 and 0.73064, respectively. This measures the change due to digitization of each group's own outline.

![Original FeatFlow and digitized Lethe reference skirts](artifacts/leg_hysing/featflow_and_lethe_skirts.png)

The table intersects the standard donor-momentum PLIC gas field with the original segment geometry at 3 s. Going from 16 to 64 cells per diameter improves full-domain overlap for every group. The fine-grid skirt comparison still misses the reference gas below the cut. [Digitized comparison on the same fields](HYSING-GEOMETRIC-OVERLAP.md)

| Cells per diameter | Group | Full Jaccard | Skirt Jaccard | Skirt symmetric difference (m²) |
|---:|---|---:|---:|---:|
| 16 | TP2D | 0.81191 | 0.000000 | 0.0096915 |
| 16 | FreeLIFE | 0.78484 | 0.000649 | 0.0126604 |
| 16 | MooNMD | 0.81171 | 0.048926 | 0.0087854 |
| 32 | TP2D | 0.94020 | 0.000000 | 0.0035703 |
| 32 | FreeLIFE | 0.89682 | 0.016690 | 0.0063404 |
| 32 | MooNMD | 0.94599 | 0.157602 | 0.0025965 |
| 64 | TP2D | 0.97360 | 0.000000 | 0.0022769 |
| 64 | FreeLIFE | 0.92238 | 0.000088 | 0.0052614 |
| 64 | MooNMD | 0.94683 | 0.000234 | 0.0022737 |

The two larger original TP2D satellites each occupy the equivalent of 18 full cells on the 64-cell-per-diameter mesh. Both contain zero computed gas at 3 s. The arc-weighted mean distances from their boundaries to the nearest computed half-fraction contour are 327.94 and 328.01 mm. In contrast, each of the three smaller components occupies less than 0.16 of a cell. The archive gives each component's bounds and matched gas area.

## Timing of the Case 2 shape discrepancy

The 64-cell donor solution uses full explicit viscous stress and standard divergence curvature. The table compares its unsmoothed half-fraction circularity with all three original time histories at the actual accepted time. At 2 s the largest absolute discrepancy is 0.045. At 2.25 s it exceeds 0.126 for every group and at 2.4 s the discrepancies range from 0.199 to 0.250. The computed circularity increases over this interval while all three reference values decrease. Replacing the initially sampled disk with exact intersections changes the computed circularity by less than 0.0003 at the five observations. This locates a discrepancy in overall interface deformation before the 2.5 s late-switch tests. It does not identify a physical breakup time for each reference satellite.

| Actual solver time (s) | TensorFVM | TP2D | FreeLIFE | MooNMD |
|---:|---:|---:|---:|---:|
| 2.00000 | 0.71909 | 0.69131 | 0.67438 | 0.69009 |
| 2.25005 | 0.76976 | 0.62459 | 0.60679 | 0.64370 |
| 2.40001 | 0.81047 | 0.58702 | 0.56067 | 0.61094 |
| 2.50000 | 0.83034 | 0.62386 | 0.53916 | 0.59067 |
| 3.00000 | 0.84409 | 0.71462 | 0.46471 | 0.51437 |

## Curvature control from 1.5 s

Start from the same initial disk and use divergence curvature through 1.5 s. Change the curvature operator for the rest of the run. The oriented_weighted row also enables mixed-cell interpolation of face curvature at the same time. All arms use backward-Euler stress and corrected PLIC momentum. The [thin-layer curvature control](HYSING-FACET-LAYERS.md) describes the oriented facet fit and its analytic annulus errors. Each entry is the maximum absolute circularity error against the three original curves at that arm's actual sampling time. The time headings are nominal seconds.

| Cells per diameter | Curvature from 1.5 s | 2.00 | 2.25 | 2.40 | 2.50 | 3.00 |
|---:|---|---:|---:|---:|---:|---:|
| 16 | divergence | 0.01054 | 0.03939 | 0.14502 | 0.13837 | 0.14844 |
| 16 | adaptive_height | 0.01385 | 0.05029 | 0.13958 | 0.16489 | 0.23062 |
| 16 | facet_normal | 0.01349 | 0.02912 | 0.14795 | 0.12096 | 0.17158 |
| 16 | oriented_facet | 0.02349 | 0.01925 | 0.12198 | 0.16794 | 0.22040 |
| 16 | oriented_weighted | 0.02422 | 0.02207 | 0.11238 | 0.16030 | 0.22007 |
| 16 | component_facet | 0.02349 | 0.01925 | 0.12198 | 0.16794 | 0.22063 |
| 32 | divergence | 0.05786 | 0.19223 | 0.27761 | 0.31057 | 0.39855 |
| 32 | adaptive_height | 0.05849 | 0.18065 | 0.26996 | 0.30741 | 0.39231 |
| 32 | facet_normal | 0.05403 | 0.17621 | 0.25302 | 0.30761 | 0.38701 |
| 32 | oriented_facet | 0.04320 | 0.12000 | 0.21326 | 0.27699 | 0.31784 |
| 32 | oriented_weighted | 0.04340 | 0.12008 | 0.21482 | 0.28565 | 0.31404 |
| 32 | component_facet | 0.04320 | 0.12000 | 0.21335 | 0.25730 | 0.32432 |
| 64 | divergence | 0.04187 | 0.17312 | 0.25677 | 0.29396 | 0.38193 |
| 64 | adaptive_height | 0.04251 | 0.16640 | 0.24873 | 0.28893 | 0.37387 |
| 64 | facet_normal | 0.03796 | 0.16732 | 0.25172 | 0.29137 | 0.37716 |
| 64 | oriented_facet | 0.03132 | 0.14912 | 0.18868 | 0.22609 | 0.31574 |
| 64 | oriented_weighted | 0.03147 | 0.13224 | 0.20342 | 0.21622 | 0.30076 |
| 64 | component_facet | 0.03132 | 0.14912 | 0.18640 | 0.22545 | 0.31569 |

## Terminal skirt geometry after the curvature switch

Both arms use corrected PLIC momentum and implicit viscosity. The component fit starts at 1.5 s from the same solver history as the divergence run. Jaccard is the exact area of intersection divided by the area of union below the common skirt cut. For the two largest original TP2D satellites, the final two columns give the fraction of each polygon occupied by numerical gas and the mean distance from its boundary to the numerical half-fraction contour.

| Cells per diameter | Curvature | TP2D Jaccard | FreeLIFE Jaccard | MooNMD Jaccard | TP2D satellite area occupied (%) | Mean boundary distance (mm) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | divergence | 0.05356 | 0.11102 | 0.11945 | 21.70 / 21.49 | 17.11 / 17.11 |
| 16 | component_facet | 0.03481 | 0.23756 | 0.14003 | 13.06 / 12.78 | 18.34 / 18.38 |
| 32 | divergence | 0.00000 | 0.00868 | 0.05228 | 0.00 / 0.00 | 353.16 / 354.10 |
| 32 | component_facet | 0.00000 | 0.02418 | 0.01294 | 0.00 / 0.00 | 25.97 / 25.08 |
| 64 | divergence | 0.00000 | 0.00000 | 0.00000 | 0.00 / 0.00 | 329.33 / 329.37 |
| 64 | component_facet | 0.00000 | 0.00000 | 0.00490 | 0.00 / 0.00 | 26.38 / 29.63 |

At 32 cells per diameter the two largest TP2D satellites have only roundoff-level numerical gas occupancy with either operator. Their mean distances to the numerical contour fall from 353.16 and 354.10 mm with divergence to 25.97 and 25.08 mm with the component fit. The numerical half-fraction contour count changes from one to three. [Signed centroid and area errors](HYSING-SATELLITE-OFFSETS.md) · [Detached contour motion](HYSING-SATELLITE-MOTION.md) · [Affine phase transport](HYSING-AFFINE-FACE-TRANSPORT.md) · [Opposed momentum transport](HYSING-COUNTERFLOW-FCT.md) · [Swept mass positions](HYSING-SWEPT-MASS-CENTROIDS.md) · [Gas inventory](HYSING-CONNECTED-PHASE-INVENTORY.md) · [Terminal satellite histories](HYSING-SATELLITE-EPISODES.md)

## Starting time for the component fit

Advance from the initial disk with divergence curvature until the indicated time. The zero-time row uses the component fit for the entire simulation. All rows end at 3 s and use the same momentum transport and implicit stress. The circularity column is the maximum absolute error against the three native histories.

| Cells per diameter | Switch time (s) | Circularity error | Numerical contours | TP2D skirt Jaccard | FreeLIFE skirt Jaccard | MooNMD skirt Jaccard |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 0.23448 | 3 | 0.21063 | 0.09969 | 0.01393 |
| 16 | 1 | 0.22102 | 3 | 0.20432 | 0.22283 | 0.02580 |
| 16 | 1.5 | 0.22063 | 3 | 0.03481 | 0.23756 | 0.14003 |
| 16 | 2 | 0.18383 | 3 | 0.05886 | 0.26033 | 0.16125 |
| 32 | 0 | 0.31849 | 3 | 0.00111 | 0.01885 | 0.02196 |
| 32 | 1 | 0.31488 | 4 | 0.00000 | 0.00966 | 0.02078 |
| 32 | 1.5 | 0.32432 | 3 | 0.00000 | 0.02418 | 0.01294 |
| 32 | 2 | 0.37599 | 3 | 0.00000 | 0.00624 | 0.03583 |
| 64 | 0 | 0.31727 | 3 | 0.00000 | 0.00000 | 0.00276 |
| 64 | 1 | 0.30857 | 5 | 0.00000 | 0.00829 | 0.00522 |
| 64 | 1.5 | 0.31569 | 3 | 0.00000 | 0.00000 | 0.00490 |
| 64 | 2 | 0.33628 | 5 | 0.00000 | 0.00000 | 0.00000 |

## Solver trajectories and extrema

The oriented trajectory uses oriented facets from the initial disk with implicit viscosity.

The trajectory comparison samples all three original histories on the same 60 times from 0.05 to 3.00 s, spaced by 0.05 s. Each run checks 360 values. Use the cell-centred gas first moment and volume-weighted rise speed. The table reports the largest of the three group-specific mean absolute errors per observable. All runs use corrected PLIC momentum, harmonic vertex viscosity and the AMG pressure projection. [Interpolated SI reference for the installed command](artifacts/leg_hysing/featflow_trajectory_reference.json)

| Case | Cells per diameter | Viscous stress | Centroid MAE (mm) | Speed MAE (mm/s) |
|---:|---:|---|---:|---:|
| 1 | 8 | explicit | 7.109 | 5.311 |
| 1 | 8 | implicit | 6.107 | 5.858 |
| 1 | 16 | explicit | 3.407 | 3.002 |
| 1 | 16 | implicit | 2.937 | 2.799 |
| 1 | 16 | oriented | 2.415 | 1.936 |
| 1 | 32 | explicit | 1.260 | 0.610 |
| 1 | 32 | implicit | 1.077 | 0.583 |
| 1 | 32 | oriented | 4.292 | 2.398 |
| 1 | 64 | explicit | 0.623 | 1.414 |
| 1 | 64 | implicit | 0.570 | 1.390 |
| 1 | 64 | oriented | 13.834 | 9.972 |
| 2 | 8 | explicit | 9.087 | 21.432 |
| 2 | 8 | implicit | 8.597 | 15.241 |
| 2 | 16 | explicit | 4.369 | 5.279 |
| 2 | 16 | implicit | 2.729 | 5.699 |
| 2 | 16 | oriented | 3.850 | 4.783 |
| 2 | 32 | explicit | 5.512 | 3.228 |
| 2 | 32 | implicit | 4.947 | 3.618 |
| 2 | 32 | oriented | 5.985 | 4.084 |
| 2 | 64 | explicit | 4.531 | 3.663 |
| 2 | 64 | implicit | 4.351 | 3.530 |
| 2 | 64 | oriented | 5.638 | 3.628 |

The following independent run records quantities at every accepted solver step with backward-Euler stress. Circularity is 2√(πA)/P, using the integrated gas area and the total unsmoothed half-fraction contour length. The extrema are sampled values. Finite time and space resolution affect their values and locations.

| Case | Cells per diameter | Peak speed (m/s) and time | Minimum circularity and time | Height at 3 s (m) |
|---:|---:|---|---|---:|
| 1 | 8 | 0.24210 (0.896) | 0.74917 (2.529) | 1.09723 |
| 1 | 16 | 0.24224 (0.957) | 0.88908 (1.964) | 1.08947 |
| 1 | 32 | 0.24192 (0.918) | 0.89909 (1.882) | 1.08147 |
| 1 | 64 | 0.24155 (0.920) | 0.89879 (1.900) | 1.07915 |
| 2 | 8 | 0.25689 (0.638) / 0.23993 (1.565) | 0.63728 (3.000) | 1.10781 |
| 2 | 16 | 0.25322 (0.701) / 0.23908 (1.836) | 0.61685 (3.000) | 1.13301 |
| 2 | 32 | 0.25140 (0.713) / 0.24098 (2.002) | 0.72546 (1.894) | 1.14241 |
| 2 | 64 | 0.25078 (0.722) / 0.24006 (2.038) | 0.71343 (1.973) | 1.14029 |

## Reproduce

Set FEATFLOW to the pinned checkout's src/assets/files/bubble2 directory, or the BoSSS checkout's examples/RisingBubble/Featflow_referenceData directory. LETHE points to the checkout at revision 156cc051038a296fb16897f1a942c54d6b3b44ba.

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_featflow.py "$FEATFLOW"
python scripts/verify_hysing_featflow.py "$FEATFLOW" --trajectory-reference > /tmp/featflow-reference.json
python scripts/verify_hysing_featflow.py "$FEATFLOW" --compare-digitization "$LETHE" --plot /tmp/featflow-skirts.png
python scripts/verify_hysing_featflow.py "$FEATFLOW" --shape-case 2 --cpd 16 32 64
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --cpd 64
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --cpd 64 --exact-disc
for curvature in divergence adaptive_height facet_normal oriented_facet component_facet; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature "$curvature" --curvature-start 1.5
done
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature oriented_facet --mixed-cell-weighting --curvature-start 1.5
for start in 0 1 1.5 2; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --terminal-shape --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature component_facet --curvature-start "$start"
done
for m in divergence component_facet; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --terminal-shape --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature "$m"
done
for c in 1 2; do
  python scripts/verify_hysing_featflow.py "$FEATFLOW" --extrema-case "$c" --cpd 8 16 32 64 --implicit-viscosity --flux-corrected-momentum
  python -m tensorfvm.twophase_gap.hysing_trajectory /tmp/featflow-reference.json --case "$c" --cpd 8 16 32 64 --pressure amg --momentum plic_fct
  python -m tensorfvm.twophase_gap.hysing_trajectory /tmp/featflow-reference.json --case "$c" --cpd 8 16 32 64 --pressure amg --momentum plic_fct --implicit-viscosity
  python -m tensorfvm.twophase_gap.hysing_trajectory /tmp/featflow-reference.json --case "$c" --cpd 16 32 64 --pressure amg --momentum plic_fct --implicit-viscosity --curvature oriented_facet
done
~~~

## Reproducing the pressure and interface benchmarks

| Question | Solver benchmark | Chinese worked example |
|---|---|---|
| How much error comes from viscosity and pressure coupling? | [Decaying vortex and two-material Stokes checks](RT0-IMPLICIT-STOKES.md) | [Separate spatial and temporal error](https://github.com/cxs503/TensorAcademy/blob/951cf3c119c025cbb37ac648690139342bdd381b/docs/RT0-IMPLICIT-STOKES.md) |
| Does the interface force recover the prescribed pressure work? | [Oblique segment, static jump and finite-depth wave](RT0-INTERFACE-PRESSURE-JUMP.md) | [Calculate the initial interfacial acceleration](https://github.com/cxs503/TensorAcademy/blob/1301fa7e056383945fe2d883ab30e12116ab2107/docs/RT0-INTERFACE-PRESSURE-JUMP.md) |
| Does changing density units change the three-second trajectory? | [Shared and independent clocks, three reference groups](HYSING-RT0-DENSITY-UNIT-CLOCKS.md) | [Reproduce the unit conversion](https://github.com/cxs503/TensorAcademy/blob/main/docs/HYSING-RT0-DENSITY-UNIT-CLOCKS.md) |
| Does reconstructed curvature recover the gas pressure and the rising skirt? | [Static Laplace jump and matched full-tank histories](HYSING-RECONSTRUCTED-JUMP.md) | [Measure pressure, rise speed and skirt area](https://github.com/cxs503/TensorAcademy/blob/main/docs/HYSING-RECONSTRUCTED-JUMP.md) |
| How much of each reference skirt is captured? | [Geometric coverage, missed area and spurious area](HYSING-SKIRT-COVERAGE.md) | [Measure the three independent reference skirts](https://github.com/cxs503/TensorAcademy/blob/main/docs/HYSING-SKIRT-COVERAGE.md) |
| How do I run the coupled solver with diameter and gravity-speed units? | [Installed solver command and unit regression](HYSING-LENGTH-VELOCITY-UNITS.md) | [Convert sample times and pressure back to SI](https://github.com/cxs503/TensorAcademy/blob/main/docs/HYSING-LENGTH-VELOCITY-UNITS.md) |
