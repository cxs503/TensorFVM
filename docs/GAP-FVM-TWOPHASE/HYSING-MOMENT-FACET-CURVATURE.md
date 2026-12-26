# Surface tension from phase-moment-oriented facets

The facet curvature fit accepts the cell-centred vector first moments of the occupied phase. In each mixed cell, solve for the normal of the half-plane whose first moment has the supplied direction, then choose the plane offset from the cell fraction. Cells with an unidentifiable moment direction use the existing ELVIRA normal. Physical distances and normals are scaled for rectangular cells before fitting the local variation of normal with position. The balanced surface-force operator uses the resulting curvature in the same face difference as the pressure gradient. For a reflected sidewall the normal component of the first moment changes sign.

## Independent curvature control

The reference circle has radius 0.213 m and centre (0.487, 0.493) m. A regular polygon with 2,048 and then 4,096 vertices supplies areas and first moments by intersection with cells. For the exterior liquid phase the exact curvature is −1/R. The table uses 4,096 vertices. The mean weights each cell by its gas fraction times its liquid fraction. Maximum errors use cells where that product exceeds 0.0001. [Polygon-area errors, both vertex refinements and coupled field results](artifacts/leg_hysing/moment_facet_curvature.json)

| Cells along x | dy/dx | ELVIRA mean error (%) | Moment mean error (%) | ELVIRA max error (%) | Moment max error (%) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.0 | 2.2244 | 0.1026 | 7.9068 | 0.2629 |
| 32 | 1.5 | 1.7969 | 0.1846 | 5.7014 | 0.5058 |
| 64 | 1.0 | 2.1060 | 0.0379 | 10.4703 | 0.1550 |
| 64 | 1.5 | 1.7788 | 0.0480 | 6.5189 | 0.1522 |
| 128 | 1.0 | 1.0796 | 0.0168 | 8.1035 | 0.0802 |
| 128 | 1.5 | 1.4447 | 0.0205 | 9.7409 | 0.0925 |

## Transported moments in Hysing Case 2

Both moment-transport runs branch at 2.95 s, couple identical limited gas fluxes to donor momentum and update pressure. The original run orients curvature facets with ELVIRA; the experimental run takes their directions from the numerically transported moments. Each run shares its time grid with its own PLIC and PLIC/FCT controls. The original TP2D, FreeLIFE and MooNMD contours are the independent 3 s reference. [Matched donor momentum comparison](HYSING-COUPLED-MOMENT-FEEDBACK.md)

| Cells per diameter | Group | ELVIRA area L1 (cm²) | Moment area L1 (cm²) | ELVIRA skirt L1 (cm²) | Moment skirt L1 (cm²) |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 233.3325 | 233.3569 | 71.5844 | 71.5823 |
| 16 | FreeLIFE | 260.7747 | 260.7158 | 58.7184 | 58.6714 |
| 16 | MooNMD | 188.4972 | 188.6051 | 58.2868 | 58.4149 |
| 32 | TP2D | 86.1376 | 86.1066 | 38.2881 | 38.2747 |
| 32 | FreeLIFE | 179.9347 | 179.8916 | 64.3609 | 64.3434 |
| 32 | MooNMD | 90.3021 | 89.9895 | 34.1371 | 34.1098 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_facet_moment_curvature.py
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --moment-curvature
```

## Static Young–Laplace pressure balance

Use the same off-grid bubble with the Case 2 density and viscosity ratios and surface tension, zero gravity and zero initial velocity. Set the pressure to the analytic gas jump times the gas fraction, then advance one stable step with implicit stress and AMG projection. The exact 2-D pressure jump is σ/R = 9.201877934 Pa and the equilibrium velocity is zero. Fit the new pressure to the centred initial gas fraction. An additional control supplies the exact curvature directly to the force operator and reproduces the pressure jump to roundoff.

| Square cells per side | Step (s) | ELVIRA jump error (%) | Moment jump error (%) | ELVIRA peak speed (m/s) | Moment peak speed (m/s) |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.0248901 | 0.67349 | 0.08288 | 0.00048266 | 1.6104e-05 |
| 64 | 0.00879999 | 0.67897 | 0.01963 | 0.0002835 | 6.021e-06 |
| 128 | 0.00311127 | 0.54925 | 0.00531 | 0.00014947 | 1.7756e-06 |

```sh
python scripts/verify_facet_moment_curvature.py --pressure-step --cells 32 64 128 --vertices 4096
```
