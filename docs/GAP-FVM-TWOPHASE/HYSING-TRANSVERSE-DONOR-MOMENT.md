# Transverse phase moment on limited faces

The experimental unsplit phase update in the Case 2 feedback driver blends a geometrically reconstructed gas-area flux with upwind gas-area flux. The existing limiter scales the geometric transverse first-moment flux by the high-order coefficient. The optional `--donor-tangent` control also transports the upwind donor's transverse centroid on the remaining flux. For signed Courant number C and centred gas moment m in the upwind cell, this term is (1−λ)Cm. Both cells on a face receive the same signed transfer in their balance. The low-order centroid is used only where λ is below one. [Per-grid and per-group evidence](artifacts/leg_hysing/donor_transverse_moment.json)

## Frozen terminal velocity

Initialize gas area and both moments from each original terminal polygon. Trace the polygon under the frozen MAC velocity to obtain an independent one-step reference. The full-step absolute error in the first-moment increment has units of m³. The paired fluxes give the same area update at this step. Endpoint tracing at two polygon subdivisions estimates the reference sensitivity.

| Cells per diameter | Group | Existing error (10⁻⁶ m³) | Donor-centroid error (10⁻⁶ m³) |
|---:|---|---:|---:|
| 8 | TP2D | 74.00 | 71.40 |
| 8 | FreeLIFE | 117.92 | 118.70 |
| 8 | MooNMD | 83.17 | 80.57 |
| 16 | TP2D | 19.272 | 19.236 |
| 16 | FreeLIFE | 29.671 | 29.544 |
| 16 | MooNMD | 24.768 | 24.741 |

## Native satellite translation and reversal

Translate the original left TP2D polygon by 0.0625 m in both axes and back, using Courant number 0.25 per axis. The padded domain has a quarter-cell initial offset. Integer-cell endpoint shifts give an exact permutation of independently integrated polygon fractions and centred moments. Compare the two face-balance controls with full geometric remaps of the gas moments and native PLIC. At 16 cells per parent diameter the satellite's area-equivalent diameter is 1.20 cells.

| Method | Outbound area L1 / satellite area | Return area L1 / satellite area |
|---|---:|---:|
| Limited moment flux | 69.46% | 47.85% |
| With donor centroid | 71.16% | 49.42% |
| Full geometric moment remap | 45.36% | 51.79% |
| Full geometric PLIC remap | 61.99% | 44.04% |

The moment update conserves the total area to roundoff in this test. Its donor-centroid correction does not recover the unresolved satellite shape during translation. The full geometric moment remap has the smallest outbound error on this mesh and the largest error after reversal. The archive also records independent oscillating-drop measurements for comparisons with capillary dynamics.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 8 16 --donor-tangent
python scripts/verify_hysing_satellite_moment_translation.py "$FEATFLOW" --cpd 16 32 64
python scripts/verify_moment_drop_release.py --cpd 8 --box 4 --deformation .04 --full-cycle --mode-energy --models height_facet moment_donor_tangent
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc --donor-tangent
```

On the 32-cell parent grid, the outbound/returned relative area errors are 17.88%/28.72% for the existing limited flux and 17.67%/28.58% with the donor centroid. Geometric moment remapping gives 8.64%/13.31% and geometric PLIC gives 22.89%/25.24%. The largest measured improvement on this grid comes from transporting the reconstructed material across both directions in one remap. Coupling that remap to momentum requires signed transfers on the actual staggered faces.
