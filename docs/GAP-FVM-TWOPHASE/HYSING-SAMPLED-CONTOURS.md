# Hysing Case 2 reference fragments on the solver grid

At 32 cells per diameter, sampling TP2D’s final contour on the same MAC grid yields two detached gas contours of 0.000839 and 0.000833 m². The source polygon areas are 0.001044 and 0.001042 m². Cell averaging and contour extraction retain about 80% of each area. With mass advection, full stress and harmonic vertex viscosity, the corresponding computed loops enclose 0.000000334 m² each. Using the identical observation grid leaves a factor of approximately 2500 between the measured fragment areas. The reference peak gas fraction below 0.8125 m is 1.0, compared with 0.5070 in that run. [Solver results](artifacts/leg_hysing/vertex_shear_viscosity.json)

The diagnostic closes each digitized trace by its endpoint chord and integrates the union of the even-odd filled polygons on each Cartesian cell. The scanline bands split at vertices, edge intersections and grid-face crossings, so each occupied horizontal width within a cell varies linearly across a band. The normal solver contour extractor operates on the resulting cell fractions. The independently summed chord-closed polygon areas and the even-odd filled areas differ by −0.00000377 m² for FreeLIFE and +0.00000300 m² for MooNMD. The area below the skirt cut agrees within 3 × 10⁻¹⁶ m² for all three sources and all four grids. Tests cover a crossing trace with canceling signed lobes, overlapping traces and an oblique edge on a rectangular grid.

| Reference | Cells per diameter | Peak gas fraction below cut | Closed gas contours | Areas after largest loop (m²) |
|---|---:|---:|---:|---|
| TP2D | 8 | 0.212 | 1 |  |
| TP2D | 16 | 0.810 | 3 | 0.000341381, 0.000322875 |
| TP2D | 32 | 1.000 | 3 | 0.000839123, 0.000833017 |
| TP2D | 64 | 1.000 | 3 | 0.000975775, 0.000975249 |
| FreeLIFE | 8 | 0.199 | 1 |  |
| FreeLIFE | 16 | 0.622 | 3 | 0.000169873, 1.5868e-05 |
| FreeLIFE | 32 | 1.000 | 4 | 0.00173831, 0.00159328, 0.000558328 |
| FreeLIFE | 64 | 1.000 | 6 | 0.00191604, 0.00182564, 0.000341485, 0.000300807, 1.15354e-05 |
| MooNMD | 8 | 0.141 | 1 |  |
| MooNMD | 16 | 0.349 | 1 |  |
| MooNMD | 32 | 0.717 | 3 | 0.00037848, 0.000280438 |
| MooNMD | 64 | 1.000 | 4 | 0.0011939, 0.000914033, 5.75165e-05 |

A single digitized MooNMD trace generates three closed gas contours after sampling at 32 cells per diameter. Conversely, no reference has a separate 0.5 gas contour at 8 cells per diameter. These observations quantify how the grid affects topology and motivate comparing both cell-integrated skirt area and thresholded fragment geometry. [Source revisions, reproduction command and grid measurements](artifacts/leg_hysing/sampled_contour_reference.json)

The final phase-field comparison measures position as well as total area. [Matched-grid spatial overlap](HYSING-FIELD-OVERLAP.md)
