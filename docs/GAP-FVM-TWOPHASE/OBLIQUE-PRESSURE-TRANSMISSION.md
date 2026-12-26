# Pressure transmission through an oblique material interface

Place a straight liquid–gas interface through the interior of a square-cell MAC grid. Write d and s for the signed normal distance and tangential coordinate, with liquid at d ≤ 0. Prescribe cell-centre pressure p = −ρ aₙ d − gₜ s. It is continuous at the interface and gives the same normal acceleration aₙ to both fluids. Tangential acceleration equals gₜ/ρ in each phase. For the normal experiment choose aₙ = 1 m/s² and gₜ = 0; for the tangential experiment choose aₙ = 0 and gₜ so that gas acceleration is 1 m/s². Apply the native pressure correction for 0.125 s and divide by its duration.

Compute liquid area fractions analytically in the squares. The exact target is the face-length average of the appropriate Cartesian acceleration component. Rotate the interface normal through 0°, 30°, 45°, 60° and 90°, offset it by −0.2, 0 or 0.2 cell widths relative to each face centre, and evaluate both Cartesian components and both Hysing density ratios. The table reports RMS errors in m/s² for the 18 oblique samples of each forcing and material case. The raw data also include the axis-aligned controls.

| Material case | Pressure rule | Normal forcing | Tangential forcing |
|---:|---|---:|---:|
| 1 | arithmetic | 0.149850 | 0.280408 |
| 1 | series | 0.087073 | 0.266075 |
| 1 | parallel | 0.272248 | 0.173018 |
| 1 | limited_parallel | 0.198958 | 0.211307 |
| 2 | arithmetic | 0.192174 | 0.388145 |
| 2 | series | 0.118819 | 0.387896 |
| 2 | parallel | 24.349387 | 0.279351 |
| 2 | limited_parallel | 0.279156 | 0.387260 |

As a separate reconstruction control, give the exact plane to a nine-cell patch. Fit one intercept and the two pressure coefficients in the piecewise-affine transmission basis, then integrate the resulting acceleration on the face. Its maximum error across all 120 observations is 1.139e-12 m/s². This local fit uses supplied geometry. A pressure solve based on such fluxes still requires checks of global conservation, symmetry and coercivity.

[All face observations](artifacts/leg_hysing/oblique_pressure_transmission.json) · [Axis-aligned stratified impulse](STRATIFIED-PRESSURE-VELOCITY.md) · [Circular interface observations](HYSING-TRACE-SAMPLING-ERROR.md)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_oblique_pressure_transmission.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/oblique_pressure_transmission.json
```

[Conservative global pressure solution on the same interface](PLANAR-PRESSURE-SOLVE.md)
