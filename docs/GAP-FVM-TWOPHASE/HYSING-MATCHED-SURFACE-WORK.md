# Matching affine surface work while retaining a pressure-balanced force field

Direct facet stresses conserve the force and torque of a closed interface but generate large parasitic currents in a stationary circular bubble. This CPU verification instead starts from the balanced pressure-compatible face force. It adjusts that field on each isolated interior band to match the resultant and all four components of the first force moment of the shared facet stress. [Direct stresses, virtual-work identity and original comparisons](HYSING-FACET-SURFACE-STRESS.md)

Form disjoint eight-connected bands by extending mixed cells and phase jumps by one cell. The geometric cutoff is 10⁻¹². Leave bands that reach a wall unchanged; contact-line forces can include boundary tractions. First add a constant times the phase gradient to match the isotropic part of the work tensor. This adjustment can be absorbed into the discrete pressure. For each velocity component minimize the remaining squared correction weighted by inverse phase-gradient magnitude, under constraints on its integral and two spatial first moments. A three-dimensional linear system uses scaled coordinates centred on the band. A rank-deficient system retains the balanced field if the requested moments cannot be obtained. Separated bands are corrected individually. [Reference results, conservation checks and per-step application counts](artifacts/leg_hysing/matched_surface_work.json)

## Ellipse at 31 degrees

The work error is relative to the independently integrated analytic surface work. The correction L1 is relative to the original balanced force. The last column is the largest component difference in the work per unit surface tension between the corrected field and direct facet stresses, in metres.

| Cells per side | Axis ratio | Balanced work error (%) | Matched work error (%) | Relative force correction (%) | Max work difference (m) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0.050 | 0.062 | 0.053 | 3.3e-16 |
| 32 | 2 | 5.659 | 0.302 | 5.463 | 2.2e-16 |
| 32 | 4 | 48.700 | 1.317 | 69.439 | 2.8e-16 |
| 64 | 1 | 0.012 | 0.097 | 0.088 | 4.1e-16 |
| 64 | 2 | 1.108 | 0.105 | 1.160 | 4.4e-16 |
| 64 | 4 | 22.109 | 0.420 | 24.480 | 2.2e-16 |
| 128 | 1 | 0.003 | 0.022 | 0.018 | 6.2e-16 |
| 128 | 2 | 0.251 | 0.058 | 0.285 | 1.5e-15 |
| 128 | 4 | 4.718 | 0.131 | 4.793 | 5.0e-16 |

Across the 18 geometry controls the maximum resultant component divided by σ is 1.99 × 10⁻¹². Faces outside the geometric cutoff retain their original forces.

## Static circle

Apply the correction at every step to the updated phase moments. Both columns use the aligned-moment normal. Compare pressure with σ/R and all velocities with zero. The archive includes the analytic curvature control, shape errors and the direct stress arm for the single-step runs.

| Cells per side | Steps | End (s) | Balanced pressure error (%) | Matched error (%) | Balanced peak speed (m/s) | Matched speed (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0.02489 | 0.08015 | 0.28152 | 1.7e-05 | 3.42e-05 |
| 64 | 1 | 0.00880 | 0.01909 | 0.01933 | 6.07e-06 | 6.84e-06 |
| 128 | 1 | 0.00311 | 0.00521 | 0.01430 | 1.77e-06 | 3.69e-06 |
| 32 | 3 | 0.07000 | 0.07118 | 0.28362 | 4.39e-05 | 8.12e-05 |
| 64 | 8 | 0.07000 | 0.01666 | 0.01351 | 2.78e-05 | 3.42e-05 |
| 128 | 23 | 0.07000 | 0.00376 | 0.15847 | 1.09e-05 | 0.000341 |

## Coupled Case 2

Start all branches at 2.95 s. Compare the matched branch to a separately run aligned-moment control on the same mesh. Negative changes in terminal L1 indicate improvement. Counts are summed over the coupled steps. A zero count of applied bands with zero force change means that the control was reproduced.

| Cells per diameter | Reference | Applied bands | Wall bands | Degenerate bands | Peak integral of absolute force change (N/m) | Change in full L1 (cm²) | Change in skirt L1 (cm²) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 3 | 0 | 0 | 27.25 | +0.0561 | +0.0288 |
| 16 | FreeLIFE | 3 | 0 | 0 | 27.25 | +0.1197 | +0.0633 |
| 16 | MooNMD | 3 | 0 | 0 | 27.25 | -0.0275 | -0.0462 |
| 32 | TP2D | 8 | 6 | 0 | 28.53 | +0.0484 | -0.0016 |
| 32 | FreeLIFE | 8 | 6 | 0 | 28.53 | +0.0237 | +0.0072 |
| 32 | MooNMD | 8 | 6 | 0 | 28.53 | +0.0030 | +0.0093 |
| 64 | TP2D | 70 | 17 | 1 | 54.64 | +0.0038 | +0.0020 |
| 64 | FreeLIFE | 70 | 17 | 1 | 54.64 | -0.1280 | -0.1474 |
| 64 | MooNMD | 70 | 17 | 1 | 54.64 | -0.1558 | -0.0035 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_capillary_work.py
python scripts/verify_facet_moment_curvature.py --pressure-step --surface-stress --match-work --vertices 4096
python scripts/verify_facet_moment_curvature.py --pressure-step --match-work --end-time .07 --vertices 4096
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --aligned-moment-curvature --match-work
```
