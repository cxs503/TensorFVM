# Capillary curvature across thin layers

The optional `oriented_facet` model estimates curvature from changes in PLIC normals on a 5 × 5 patch. Each facet contributes its physical length multiplied by the square of its positive normal alignment with the nearest facet midpoint. This suppresses contamination by the opposite side of a thin liquid or gas layer. The original `facet_normal` fit uses facet length alone. Both fits revert to smoothed divergence when the patch has insufficient spread.

## Exact annular layers

A liquid annulus in a unit square has outer radius 0.25 and an off-centre position. Exact disk–cell intersections give the volume fractions. Compare signed curvature separately against +1/R on the outside and −1/r on the inside. For unit surface tension, the pressure increases by 1/R entering the liquid and by another 1/r entering the gas core. Compare the balanced face force with the discrete gradient of the exact cell-average pressure. The table reports relative RMS curvature errors and relative face-force L2 errors, in percent. The layer thickness in this matrix is held in cells, so its physical width changes with resolution. [Measurements](artifacts/leg_hysing/facet_layer_curvature.json)

| Grid | Thickness in cells | Outer RMS, original / oriented | Inner RMS, original / oriented | Force L2, original / oriented | Oriented force with mixed-cell weighting |
|---:|---:|---:|---:|---:|---:|
| 32 | 2 | 182.30 / 3.44 | 248.70 / 4.58 | 210.98 / 18.55 | 4.26 |
| 32 | 3 | 102.02 / 2.21 | 149.26 / 2.11 | 120.58 / 2.09 | 2.15 |
| 32 | 4 | 5.30 / 2.21 | 36.71 / 3.95 | 25.76 / 3.11 | 3.09 |
| 64 | 2 | 426.85 / 4.38 | 496.36 / 5.22 | 436.27 / 18.59 | 4.80 |
| 64 | 3 | 255.07 / 1.79 | 304.32 / 2.61 | 253.42 / 2.07 | 2.06 |
| 64 | 4 | 23.78 / 1.79 | 27.17 / 2.52 | 45.71 / 1.99 | 2.08 |
| 128 | 2 | 916.99 / 5.60 | 983.23 / 5.77 | 894.52 / 18.79 | 5.60 |
| 128 | 3 | 559.95 / 1.87 | 610.02 / 2.36 | 528.13 / 1.96 | 2.09 |
| 128 | 4 | 49.81 / 1.87 | 74.72 / 2.21 | 94.13 / 1.86 | 1.96 |

With mixed-cell face weighting, the two neighbouring curvature values contribute according to α(1−α). A single interfacial cell supplies the face curvature when its neighbour is pure. Two pure cells use the arithmetic mean. For two-cell layers this reduces the oriented fit's face-force error from 18.5–18.8% to 4.3–5.6%. All methods here apply the face curvature to the same two-point phase difference used in the balanced pressure discretization.

## Isolated satellite equilibrium

A separate Laplace test uses a circular gas satellite of diameter 0.03647 m, the area-equivalent circle for the digitized TP2D satellite. With 32 cells across the parent diameter the satellite spans 2.33 cells. Over one capillary time the fitted pressure-jump errors with the original fit are −2.81% (centred) and +2.14% (quarter-cell offset). The oriented fit gives −25.28% and −22.23%, respectively. The finite angular range of neighbours on a small isolated component limits this estimator. At 64 cells the corresponding original errors are +0.54% and −0.61%, and oriented errors are +0.32% and −3.53%. [Isolated satellite measurements](artifacts/leg_hysing/oriented_satellite_equilibrium.json)

The component_facet choice examines the rim of a 13 × 13 cell neighbourhood around the target cell. If that rim consists entirely of one pure phase within 1e−12, the fit includes all facet orientations inside the original 5 × 5 support. Otherwise it uses directional weighting. At a boundary the rim is clipped to available cells by edge replication. The 13-cell width includes pure-phase cells adjacent to the force stencil of a small satellite. All nine annular controls give the same measurements as the oriented fit.

For the 2.33-cell satellite, component_facet gives pressure-jump errors of −2.81% (centred) and +2.14% (quarter-cell offset) with peak parasitic face speeds of 0.0991 and 0.0392 mm/s. At 64 parent cells the errors are +0.54% and −0.90%. At 16 parent cells the fragment spans 1.17 cells and its pressure errors remain +12.84% and +10.34%. The small-component treatment recovers the 32-cell Laplace control while retaining the thin-layer accuracy. [Component-aware satellite measurements](artifacts/leg_hysing/component_satellite_equilibrium.json)

## Hysing Case 2

Switching the curvature at 1.5 s on the 32-cell grid changes the maximum circularity error against the three original groups at 2.4 s from 0.25302 with the original facet fit to 0.21326 with directional weighting. At 3 s the corresponding errors are 0.38701 and 0.31784. On the 16-cell grid the 3 s error grows from 0.17158 to 0.22040. The two-grid comparison does not establish convergence of the coupled solution. [Original histories and reproduction commands](HYSING-FEATFLOW.md)

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_facet_layer_curvature.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_fragment_equilibrium.py --cpd 16 32 64 --curvature facet_normal oriented_facet component_facet
```
