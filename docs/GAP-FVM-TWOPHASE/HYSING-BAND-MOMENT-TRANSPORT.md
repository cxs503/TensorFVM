# Transporting the area and first moments of parallel bands

Translate a reconstructed band through a uniform displacement on a periodic mesh. A donor can send gas to four receiving cells. Intersect its two half-planes with each donor footprint. The difference of the two half-plane moments gives the band moment on that footprint. Scale each moment to cell units and translate it into the receiving cell's coordinates before summing. Outputs are occupied area fraction and the two integrals of displacement from the receiving cell centre in unit-cell coordinates. [Two-plane inversion](HYSING-PARALLEL-BAND-GEOMETRY.md)

A direction can be estimated from cell fractions and vector first moments. Within a 7 × 7 patch, a column spanning the entire gas strip supplies a section area and a two-dimensional centroid. A line through the centroids of complete columns or rows gives a candidate normal. The constant-width fit checks the section masses, centroid residuals, central area and both central moments. A second option takes the local tangent of a quadratic through three complete sections, allowing width and slope to vary. Cells lacking adequate evidence return an unresolved flag.

## Exact periodic translations

Eight successive translations cover widths of 0.25 and 0.75 cells, four normal orientations and three displacement vectors, including negative, axial and oblique motion. At each time the independent control clips a fresh periodic strip into the observation cells and measures both centred polygon moments. [All 48 runs](artifacts/leg_hysing/parallel_band_transport.json)

| Direction input | Runs | Maximum cell fraction error | Maximum moment-component error | Maximum global area drift (cell areas) |
|---|---:|---:|---:|---:|
| Supplied | 24 | 3.11e-15 | 6.93e-16 | 5.33e-15 |
| Estimated every step | 24 | 2.89e-15 | 6.11e-16 | 3.56e-15 |

All 5,424 mixed-cell updates in the estimated-direction runs find a strip direction. The maximum absolute sine of the angular error is 5.56e-16. This control has spatially uniform velocity and phase states representable by a single band in each occupied cell.

## Direction selection on original Hysing polygons

Integrate both phase area and vector first moments directly from each reference polygon in every cell. These are terminal geometry observations. A single-cut alternative orients the half-plane so its moment points along the observed centroid displacement. On each octant the angle of the single-cut moment varies monotonically with normal angle at fixed area. For a cell with an admissible local band, compare the Euclidean errors of the two reconstructed first moments and select the better fit. The table uses the three-section tangent and a central fit tolerance of 0.05. Additional tolerances, the constant-width fit and comparisons with Youngs fallback are archived. [Data and source digests](artifacts/leg_hysing/featflow_band_directions.json)

The columns for each method give false closures, summed absolute open-face-length error in metres, and detached area in cm². Each native aperture comes from intersecting the original segments on the grid face. [Exact face reference](HYSING-NATIVE-FACE-APERTURES.md)

| Cells per diameter | Group | Selected bands | Youngs closures | Error (m) | Detached (cm²) | Moment-aligned closures | Error (m) | Detached (cm²) | Selected closures | Error (m) | Detached (cm²) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 2 | 6 | 0.1215 | 23.782 | 2 | 0.0812 | 22.104 | 2 | 0.0801 | 22.104 |
| 16 | FreeLIFE | 14 | 18 | 0.3329 | 77.429 | 9 | 0.1640 | 47.499 | 8 | 0.1192 | 46.598 |
| 16 | MooNMD | 14 | 20 | 0.2310 | 34.598 | 8 | 0.0752 | 34.598 | 2 | 0.0545 | 34.598 |
| 32 | TP2D | 1 | 5 | 0.0758 | 22.202 | 2 | 0.0556 | 22.202 | 2 | 0.0556 | 22.202 |
| 32 | FreeLIFE | 22 | 32 | 0.3641 | 65.831 | 3 | 0.1101 | 46.570 | 6 | 0.1144 | 46.611 |
| 32 | MooNMD | 16 | 36 | 0.2594 | 31.789 | 0 | 0.0332 | 0.000 | 0 | 0.0324 | 0.000 |
| 64 | TP2D | 0 | 6 | 0.0504 | 22.484 | 2 | 0.0120 | 22.202 | 2 | 0.0120 | 22.202 |
| 64 | FreeLIFE | 15 | 32 | 0.2480 | 47.688 | 13 | 0.0827 | 46.597 | 15 | 0.0940 | 46.597 |
| 64 | MooNMD | 28 | 32 | 0.2012 | 30.795 | 6 | 0.0379 | 29.136 | 4 | 0.0221 | 0.000 |
| 128 | TP2D | 6 | 9 | 0.0373 | 22.259 | 6 | 0.0102 | 22.259 | 4 | 0.0160 | 22.200 |
| 128 | FreeLIFE | 3 | 33 | 0.1516 | 46.644 | 19 | 0.0568 | 46.570 | 18 | 0.0589 | 46.570 |
| 128 | MooNMD | 6 | 12 | 0.0577 | 0.000 | 8 | 0.0054 | 0.000 | 10 | 0.0039 | 0.000 |

At 64 cells the original MooNMD polygon is connected. Selecting 28 two-plane cells restores connectivity and reduces the number of false closures from 32 to four. TP2D uses only moment-aligned single cuts at this resolution. FreeLIFE selects 15 bands and increases its length error from 0.0827 m for the moment-aligned single cuts to 0.0940 m. A smaller cell-moment error need not improve the adjacent face aperture. Coupled breakup accuracy requires first moments evolved with the simulated velocity.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_band_transport.py
python scripts/verify_hysing_band_directions.py "$FEATFLOW" --cpd 16 32 64 128
```
