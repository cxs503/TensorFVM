# Local curvature of resolved and under-resolved interfaces

Two opt-in balanced-force curvature estimators are available in the two-phase solver. `height_variational` differentiates the polygonal height-graph length. `height_parabola` uses the existing height-function estimate where the local volume fractions define a graph. Elsewhere it fits a quadratic to the positions and slopes of nearby reconstructed interface segments in local tangent coordinates. An ill-conditioned fit falls back to the existing normal fit. [Measurements and original reference file digests](artifacts/leg_hysing/local_height_curvature.json)

## Analytic ellipse

Integrate the change in analytic tangent angle over the part of each ellipse arc in a cell. Compare against numerical curvature times arc length using the sum of absolute cell errors divided by 2π. On the 32-cell grid, the 4:1 ellipse rotated 31° has a valid height graph on 75.94% of the perimeter. Cells outside this portion contribute 40.41 percentage points to the original 41.57% error. The quadratic fit reduces total error to 19.27%. With the major axis parallel to the grid the error falls from 61.18% to 23.34%. At 128 cells and 31° the error falls from 6.82% to 3.89%. For the 32-cell circle the error increases from 0.640% to 0.652%.

## Hysing Case 2

Initialize the exact disk, advance from rest to 2 s and compare transport methods from 2 to 3 s under the same material-momentum discretization. Each curvature choice uses its own adaptive steps. The area columns give the full-domain gas-fraction L1 error at 3 s in cm². The velocity column gives time-weighted RMS distance outside the published rise-speed range in mm/s.

| Curvature | Transport | TP2D | FreeLIFE | MooNMD | Velocity |
|---|---|---:|---:|---:|---:|
| Height/facet | PLIC | 204.01 | 237.71 | 166.47 | 6.21 |
| Variational | PLIC | 204.50 | 237.95 | 166.66 | 6.21 |
| Quadratic fallback | PLIC | 185.96 | 216.86 | 168.26 | 6.81 |
| Height/facet | Phase moments | 248.13 | 274.98 | 206.87 | 5.75 |
| Variational | Phase moments | 233.09 | 267.99 | 200.87 | 5.79 |
| Quadratic fallback | Phase moments | 220.76 | 269.48 | 168.80 | 6.59 |

The terminal shape and trajectory favor different closures on this 16-cells-per-diameter mesh. The results support independent resolution and capillary-equilibrium checks before selecting a production default.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_facet_curvature.py --heights
for method in height_facet height_variational height_parabola; do
    python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature "$method" > "$method.json"
done
```
