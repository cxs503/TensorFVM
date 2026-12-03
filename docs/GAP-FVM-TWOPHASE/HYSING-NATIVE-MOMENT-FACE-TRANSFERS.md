# Signed phase and moment transfers on Hysing MAC faces

For each interior MAC face the two normal Courant numbers define a velocity varying affinely between its endpoints. On either side, intersect each donor phase representation with the region crossing the face during the frozen sweep. Record positive and negative phase transfers separately, along with both components of their first moment in the donor frame. A single face can receive material from both sides. [Phase representation](HYSING-CONSERVATIVE-MOMENT-REMAP.md)

The analytic matrix independently clips two oblique donor polygons at each of 192 faces per axis. In each axis 98 profiles change sign. Across both axes and signs there are 768 area measurements and 1,536 donor-moment measurements. For a fully occupied face with endpoint displacements −0.5 and +0.5 cells, the exact two swept triangles each occupy 1/8 of a cell, with donor-frame moment components of magnitude 1/24. [Signed errors and polygon source digests](artifacts/leg_hysing/native_moment_face_transfers.json)

## Original shapes swept by the computed terminal velocities

Run Case 2 with component curvature from 1.5 s, flux-corrected momentum and implicit stress to 3 s. Take the resulting MAC velocities and reconstruct their endpoint speeds. Use a single trial step bounded by both the solver's stable step and endpoint Courant number 0.45. Place each original reference shape on that same velocity field. Its exact swept phase is integrated directly over the native polygon intervals in horizontal or vertical slabs. Split slabs at all crossings between the fixed face, its displaced edge and the polygon sides. A two-point Gauss rule integrates the resulting areas and first moments.

The single-plane arm uses Youngs phase geometry. The moment arm receives the native subcell first moments and conservatively fits the phase. Sum the absolute face area errors in mixed donors over both axes and signs, then divide by their native total swept area. Moment errors are the sum of absolute errors in both physical donor-centred components. The trial measures one transport operation, with no feedback to pressure or momentum.

| Cells per diameter | Group | Youngs area error (%) | Moment area error (%) | Youngs moment error (m³) | Moment method error (m³) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 2.723 | 1.299 | 5.089e-06 | 2.45e-06 |
| 16 | FreeLIFE | 13.692 | 4.371 | 2.108e-05 | 7.85e-06 |
| 16 | MooNMD | 10.079 | 3.827 | 1.783e-05 | 7.629e-06 |
| 32 | TP2D | 1.967 | 0.689 | 7.907e-07 | 3.137e-07 |
| 32 | FreeLIFE | 11.698 | 3.006 | 4.564e-06 | 1.205e-06 |
| 32 | MooNMD | 7.796 | 1.295 | 3.282e-06 | 5.751e-07 |
| 64 | TP2D | 1.251 | 0.460 | 7.982e-08 | 2.923e-08 |
| 64 | FreeLIFE | 6.989 | 2.096 | 5.192e-07 | 1.735e-07 |
| 64 | MooNMD | 8.491 | 1.256 | 5.687e-07 | 1.025e-07 |

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export FEATFLOW=reference-ff/src/assets/files/bubble2
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_moment_face_flux.py
python scripts/verify_hysing_native_moment_flux.py "$FEATFLOW" --cpd 16 32 64
```

## Carry both first moments when the gas band crosses a face

A two-plane strip fitted to gas area and its projected first moment can miss the tangential first moment. To preserve the complete vector, mix a centroid-oriented strip with a second bounded density at the same area. For a strip weight w the residual needs moment (m−w m_strip)/(1−w). Find the largest feasible w by bisection against the fixed-area supporting half-plane. The component densities have values between zero and one. Their convex mixture integrates to the requested area and both moments. The flux operator integrates each component on the positive and negative parts of the swept donor. The reconstruction only uses fractions and first moments from its stencil.

The independent plane control covers 192 randomly oriented paired donors per axis. The maximum area error is 1.39e-16 donor-cell areas or smaller. In 48 periodic affine strip shear cases the optional centroid reconstruction with complete-section detection retains maximum fraction error below 2.84e-15 and maximum moment error below 1.25e-15.

Take gas fractions and moments from the independent TP2D, FreeLIFE and MooNMD terminal polygons. Use the same frozen MAC velocity, time step and polygon slab integration as in the preceding case. Sum directional mixed-donor L1 area errors on both axes and convert m² to cm². The baseline uses the existing moment mixture with complete-section recognition. The new comparison selects the centroid estimator alone to measure its contribution.

| Cells/diameter | Independent outline | Baseline flux L1 (cm²) | Centroid strip mixture (cm²) | Reduction (%) |
|---:|---|---:|---:|---:|
| 16 | TP2D | 1.06457 | 1.02882 | 3.36 |
| 16 | FreeLIFE | 3.35043 | 2.00392 | 40.19 |
| 16 | MooNMD | 3.34827 | 1.11810 | 66.61 |
| 32 | TP2D | 0.23095 | 0.21371 | 7.47 |
| 32 | FreeLIFE | 1.05876 | 0.82138 | 22.42 |
| 32 | MooNMD | 0.48952 | 0.16465 | 66.36 |

All six comparisons use one transport step at the terminal velocity. They assess flux geometry given measured moments. A time-evolving coarse calculation must also predict those moments.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_moment_face_flux.py --centroid-bands
python scripts/verify_plic_moment_shear.py --centroid-bands
python scripts/verify_hysing_native_moment_flux.py "$FEATFLOW" --cpd 16 32 --centroid-bands
```

[All transfer errors, polygon file hashes, plane controls and shear tests](artifacts/leg_hysing/centroid_band_face_flux.json)

## Evolve the coarse gas moments through the skirt window

Start the exact-disk fine Case 2 trajectory from rest with the sealed-box settings in the [restricted transport benchmark](HYSING-HALF-FACE-TRANSPORT.md). At 2.400317321 s restrict the 16 cells/diameter fine PLIC gas area and both first moments to 8 cells/diameter. Advance both coarse copies through 101 steps to 2.5 s using the same evolving velocity. After initialization each coarse copy carries its own moments. Both use the unsplit bounded face balance, transported donor moments, affine face/source terms, and conservative block moment repair. Compare the existing moment reconstruction and the centroid-band option (complete band cross sections take precedence where available). Compare both terminal fields to the same fine-grid state restricted at 2.5 s.

Area L1 sums the absolute difference in gas inventory per coarse cell, while signed skirt excess sums the differences below y = 0.8125 m. Local moment errors sum the absolute differences of integrals about each cell centre in physical units. All fractions remain between zero and one. Across both copies the largest total gas drift is 1.95e-16 m² and the maximum cut-region budget residual is 3.64e-18 m².

| Coarse representation | Full area L1 (cm²) | Skirt area L1 (cm²) | Signed skirt excess (cm²) | Skirt first-moment L1, x / y (cm³) |
|---|---:|---:|---:|---:|
| Existing moment reconstruction | 45.0580 | 9.1742 | +1.8438 | 22.7689 / 19.2062 |
| Centroid band with residual | 38.9592 | 8.3536 | +1.9850 | 21.8494 / 20.0998 |

The cellwise skirt area error falls while the signed excess and the y-moment error rise. The fine solution supplies a matched numerical reference for this passive window.

```sh
PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_evolving_moment_bands.py --cpd 16
```

[Both terminal gas fields' inventory and moment error summaries](artifacts/leg_hysing/evolving_coarse_moment_bands.json)

[Coupled centroid-band experiment](HYSING-COUPLED-CENTROID-BAND-FLUX.md) follows both reconstructions through the final second with momentum and pressure feedback.

## Check the reference polygon moments before measuring a face flux

At 64 cells per bubble diameter, the Case 2 tank contains 128 × 256 cells with width 0.0078125 m. Subdivide each of the three terminal outlines into horizontal slabs and integrate its area and both cell-centred first moments by two-point Gauss quadrature. The dimensionless cell moment is the physical first moment divided by the cell area and the corresponding cell width. For a completely filled cell it is exactly zero by symmetry. For any area fraction, a supporting planar cut gives the largest attainable moment projection along a specified unit normal.

Adding the quadrature offset to a global coordinate before subtracting the cell centre caused a loss of precision in full cells. On FreeLIFE and MooNMD, respectively, 2 and 48 cells exceeded the band fitter's 32-epsilon tolerance. Integrating the offsets in cell-centred coordinates retains the small signed contributions before summing them. The same three independent outlines now give the following results with the original tolerance.

| Outline | Gas area (m²) | Largest absolute component in a full or empty cell | Largest excess over the projected bound | Cells outside tolerance |
|---|---:|---:|---:|---:|
| TP2D | 0.1963482573 | 1.071e-16 | 8.632e-17 | 0 |
| FreeLIFE | 0.1963539083 | 1.015e-16 | 9.835e-17 | 0 |
| MooNMD | 0.1961824558 | 8.270e-17 | 7.986e-17 | 0 |

The analytic control is a rectangle in row 145 with 73 unevenly spaced edge vertices. The leftmost gas cell is three-quarters full with horizontal first moment 0.09375 and zero vertical moment. This case isolates the accuracy of the reference integral before velocity or pressure enters the comparison. [Independent outlines and six input digests](artifacts/leg_hysing/projected_native_moments64.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_hysing_gate.py -k subdivided_row
python scripts/verify_hysing_projected_moments.py "$FEATFLOW" --cpd 64
```

## Native reference transfers and simulated rise at 64 cells per diameter

Evolve Case 2 from rest on the 128 × 256 grid and freeze the projected velocity at 3 s. For the transport measurement place each independent terminal outline on this field and integrate the signed area swept by each face over 0.00311126555 s. Compare the exact polygon integral with the reconstruction on mixed donor cells. The sums cover both axes and both signs. In a separate measurement on the **simulated gas**, integrate the same velocity over its reconstructed subcell moments. Both measurements reuse the identical MAC state.

| Independent outline | Original moment flux L1 (cm²) | Centroid-band flux L1 (cm²) | Reduction | Published rise speed (m/s) |
|---|---:|---:|---:|---:|
| TP2D | 0.05167 | 0.05004 | 3.16% | 0.216815 |
| FreeLIFE | 0.29795 | 0.21644 | 27.36% | 0.205356 |
| MooNMD | 0.17429 | 0.06115 | 64.91% | 0.213172 |

The simulated gas gives 0.21789274 m/s with the cell-centre observation, 0.21793449 m/s with the normal velocity gradient, and 0.21803995 m/s using both gradients. The last value exceeds the fastest published rise speed by 0.001225 m/s. This measurement uses the gas from the common from-rest solver. Assess the time-evolving centroid bands in the [coupled experiment](HYSING-COUPLED-CENTROID-BAND-FLUX.md).

With the reference directory prepared above, reproduce both measurements with one from-rest run. The archived JSON contains the six input digests, mixed-donor moment errors in m³, and individual group speed errors. [Archive](artifacts/leg_hysing/centroid_flux_and_rise64.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_fine_centroid_flux.py "$FEATFLOW" --cpd 64
```

## Follow the 32-to-16 restricted moment transport for 400 accepted steps

Start the exact-disk Case 2 fine solution from rest. At 2.400115269 s, restrict the gas area, both centred first moments and staggered velocities from 32 to 16 cells per diameter. Hold the fine velocities common to both coarse methods. Each method then evolves its own gas area and moments to 2.5 s. The independent run used for the [spline replay](artifacts/leg_hysing/restricted_skirt_spline_evolving.json) agrees on the accepted time endpoints and all 400 fine steps. Its terminal skirt gas area agrees with the restricted moment benchmark within 2e-18 m².

| Coarse flux | Whole-field area L1 (cm²) | Skirt area L1 (cm²) | Signed skirt gas error (cm²) | Skirt moment L1, x / y (cm³) |
|---|---:|---:|---:|---:|
| Original moment reconstruction | 23.0116 | 6.2979 | −0.6086 | 4.2396 / 12.9042 |
| Centroid band | 20.3840 | 4.9349 | −0.8196 | 3.2521 / 9.7264 |

At this resolution both skirt moment components and the cellwise area discrepancy decrease. The signed gas deficit grows because errors with opposite signs cancel when summed. Both methods keep all fractions within [0, 1] and their cut-region gas budgets close within 2e-19 m². This reference is a restricted fine numerical solution driven from rest. [Terminal statistics](artifacts/leg_hysing/evolving_coarse_moment_bands32.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_evolving_moment_bands.py --cpd 32 > evolving-32.json
python scripts/check_hysing_evolving_moment_bands.py evolving-32.json
```

The [covariance-weight experiment](HYSING-CENTROID-BAND-WEIGHT.md) tests how the centroid strip weight changes signed face transfer on these three grids.

## Average the terminal velocity over each independent gas outline

At 3 s freeze the native Case 2 MAC velocity. Apply the same bilinear velocity interpolant to the simulated Youngs PLIC gas and to each original independent polygon. The PLIC mixed moment uses closed triangle and trapezoid formulas. The polygon reference integrates the mixed moment with two-point Gauss quadrature on slabs split at grid and edge crossings. Reassembling the cell moments into the domain integral of (x − 0.473 m)(y − 1.131 m) agrees with signed triangle integration of each original outline to within 1.3 × 10⁻¹⁷ m⁴ on all three grids. The polygon-weighted observation uses the simulated velocity at all points. Published rise speeds use each group’s own solution.

| Cells/diameter | Group | Simulated gas (m/s) | Original outline on same field (m/s) | Published (m/s) | Outline-weighted minus published (mm/s) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 0.2092888 | 0.2258959 | 0.2168150 | +9.0809 |
| 16 | FreeLIFE | 0.2092888 | 0.2225580 | 0.2053557 | +17.2023 |
| 16 | MooNMD | 0.2092888 | 0.2172698 | 0.2131725 | +4.0973 |
| 32 | TP2D | 0.2188307 | 0.2223341 | 0.2168150 | +5.5191 |
| 32 | FreeLIFE | 0.2188307 | 0.2177820 | 0.2053557 | +12.4264 |
| 32 | MooNMD | 0.2188307 | 0.2139182 | 0.2131725 | +0.7458 |
| 64 | TP2D | 0.2180400 | 0.2178690 | 0.2168150 | +1.0540 |
| 64 | FreeLIFE | 0.2180400 | 0.2126812 | 0.2053557 | +7.3255 |
| 64 | MooNMD | 0.2180400 | 0.2083690 | 0.2131725 | -4.8035 |

At 64 cells per diameter, replacing the simulated gas by the FreeLIFE outline reduces the speed discrepancy from +12.6843 to +7.3255 mm/s. The change crosses zero for MooNMD, from +4.8675 to −4.8035 mm/s. The simulated-gas bilinear and affine observations differ by about 0.000019 mm/s on this mesh. These measurements isolate the effect of the observation region on a fixed numerical field. They do not recover any group’s original velocity field. [Source digests, affine controls and signed discrepancies](artifacts/leg_hysing/bilinear_terminal_contours.json)

Use the pinned FEATFLOW files and the from-rest solver setup above.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_bilinear_plic_observation.py
python scripts/check_hysing_polygon_xy.py "$FEATFLOW"
for n in 16 32 64; do
  python scripts/verify_hysing_bilinear_contours.py "$FEATFLOW" --cpd "$n" --check-archive || exit 1
done
```

## Gas spread on native contours and on reconstructed cells

At 3 s measure the area-weighted covariance of gas position in m², including all disconnected gas components. The horizontal-to-vertical spread ratio is the square root of Cxx/Cyy, using the fixed tank axes. Integrate the three centred second moments (xx, xy, yy) on each PLIC half-plane, including the intrinsic variance 1/12 along each unit-cell axis in a full cell. Shift each contribution to the global gas centroid. Signed triangle integration on each original contour provides a mesh-independent reference. The area-weighted variance of the component centroids gives the between-component part of the vertical variance.

| Cells/diameter | Reference | Native aspect | Raster PLIC aspect | Simulated aspect | Simulated error (%) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 1.521124 | 1.522265 | 1.367289 | -10.113 |
| 16 | FreeLIFE | 1.396942 | 1.398254 | 1.367289 | -2.123 |
| 16 | MooNMD | 1.602368 | 1.605185 | 1.367289 | -14.671 |
| 32 | TP2D | 1.521124 | 1.521266 | 1.569829 | +3.202 |
| 32 | FreeLIFE | 1.396942 | 1.397424 | 1.569829 | +12.376 |
| 32 | MooNMD | 1.602368 | 1.603544 | 1.569829 | -2.031 |
| 64 | TP2D | 1.521124 | 1.521122 | 1.640900 | +7.874 |
| 64 | FreeLIFE | 1.396942 | 1.397056 | 1.640900 | +17.464 |
| 64 | MooNMD | 1.602368 | 1.602583 | 1.640900 | +2.405 |

The raster column reconstructs the reference polygons after exact cell-area averaging. The simulated column uses the evolved gas field on the same mesh. On the 64-cell grid the raster aspect differs by at most 0.014% from the original outlines, whereas the simulated aspect exceeds all three references. For TP2D, FreeLIFE and MooNMD respectively, the fractions of vertical variance due to component centroid separation are 23.979%, 35.747%, 0.000%. The remaining vertical variance is internal to the individual components. [Covariance matrices, original input digests and spread ratios](artifacts/leg_hysing/terminal_gas_covariance.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_plic_phase_covariance.py
for n in 16 32 64; do
  python scripts/verify_hysing_gas_covariance.py "$FEATFLOW" --cpd "$n" --check-archive || exit 1
done
```
