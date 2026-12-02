# Conservative facet stress and affine virtual work

At constant surface tension σ an isolated planar interface has zero resultant and torque. Its work against any affine velocity field is determined by the symmetric tensor Mᵢⱼ = ∫ xᵢ fⱼ dA = −σ ∮ tᵢ tⱼ ds, where t is the unit tangent. Integrate the right-hand side directly on the analytic ellipse, split into four quadrants with 16- and 32-point Gaussian quadrature. Sum the numerical forces and their first moments at the actual staggered face locations. The relative error below uses the Frobenius norm of M. This tests translation, rotation and linear deformation of the whole interface. [Analytic tensor, quadrature differences, net forces, torque and component errors](artifacts/leg_hysing/facet_stress_work.json)

The experimental `csf_balance="facet_stress"` integrates σ t⊗t over each PLIC facet per unit cell area. Normal stresses are cell-centred and the shear stress is averaged onto shared vertices. Taking their staggered divergence conserves total force and torque for an isolated interface. Boundary vertices have zero shear traction. The balanced controls use curvature times the volume-fraction gradient. [Facet normals, lengths and fit radii](HYSING-ELLIPSE-FACET-CURVATURE.md)

| Grid | Axes ratio | Angle | Balanced 5 × 5 error (%) | Balanced 3 × 3 (%) | Stress ELVIRA (%) | Stress aligned (%) | Max resultant component / σ | Torque / σ (m) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 0.050 | 0.047 | 0.327 | 0.062 | 1.1e-16 | 8.7e-18 |
| 32 | 1 | 31 | 0.050 | 0.047 | 0.327 | 0.062 | 6.7e-16 | -1.9e-16 |
| 32 | 2 | 0 | 8.385 | 2.260 | 1.387 | 0.150 | 6.7e-16 | -1.6e-17 |
| 32 | 2 | 31 | 5.659 | 1.836 | 1.668 | 0.302 | 4.4e-16 | 0.0e+00 |
| 32 | 4 | 0 | 51.140 | 25.402 | 3.652 | 0.800 | 5.6e-16 | 1.4e-17 |
| 32 | 4 | 31 | 48.700 | 24.839 | 5.314 | 1.317 | 6.7e-16 | 0.0e+00 |
| 64 | 1 | 0 | 0.012 | 0.011 | 0.084 | 0.097 | 3.1e-16 | -1.5e-17 |
| 64 | 1 | 31 | 0.012 | 0.011 | 0.084 | 0.097 | 6.7e-16 | 9.9e-17 |
| 64 | 2 | 0 | 2.336 | 0.553 | 0.327 | 0.131 | 7.8e-16 | 1.2e-16 |
| 64 | 2 | 31 | 1.108 | 0.401 | 0.416 | 0.105 | 4.4e-16 | -5.6e-17 |
| 64 | 4 | 0 | 23.974 | 6.365 | 0.760 | 0.404 | 2.2e-16 | 2.0e-17 |
| 64 | 4 | 31 | 22.109 | 7.055 | 1.918 | 0.420 | 6.7e-16 | 0.0e+00 |
| 128 | 1 | 0 | 0.003 | 0.003 | 0.042 | 0.022 | 8.6e-16 | -2.9e-16 |
| 128 | 1 | 31 | 0.003 | 0.003 | 0.042 | 0.022 | 1.1e-15 | -5.6e-17 |
| 128 | 2 | 0 | 0.599 | 0.141 | 0.154 | 0.052 | 4.5e-16 | 7.6e-17 |
| 128 | 2 | 31 | 0.251 | 0.095 | 0.154 | 0.058 | 8.9e-16 | 1.1e-16 |
| 128 | 4 | 0 | 7.911 | 2.042 | 0.328 | 0.106 | 4.4e-16 | -1.4e-16 |
| 128 | 4 | 31 | 4.718 | 1.598 | 0.400 | 0.131 | 6.7e-16 | 5.6e-17 |

## Static gas bubble

The balanced pressure gradient cancels the uniform curvature force of an exact circle. Discrete facet stresses have good integrated work yet introduce a local force that the pressure solve cannot cancel. The table checks a single Young–Laplace projection step from exact equilibrium at the Case 2 density ratio. Both numerical branches use the same aligned moment directions. The direct stress option has substantial parasitic currents and remains experimental.

| Grid | Balanced pressure error (%) | Stress pressure error (%) | Balanced peak speed (m/s) | Stress peak speed (m/s) |
|---:|---:|---:|---:|---:|
| 32 | 0.0801 | 28.497 | 1.7e-05 | 0.8709 |
| 64 | 0.0191 | 46.661 | 6.069e-06 | 0.6967 |
| 128 | 0.0052 | 78.291 | 1.767e-06 | 0.8987 |

## Hysing terminal contour

Compare the aligned-moment branch under both force discretizations, from 2.95 to 3 s. Each trial uses a shared time step with its own standard and donor controls. Areas and skirt errors are summed cellwise in cm².

| Grid (cells per diameter) | Group | Balanced area | Stress area | Balanced skirt | Stress skirt |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 233.358 | 232.230 | 71.592 | 71.812 |
| 16 | FreeLIFE | 260.738 | 260.022 | 58.694 | 59.427 |
| 16 | MooNMD | 188.588 | 188.461 | 58.391 | 59.325 |
| 32 | TP2D | 86.096 | 85.730 | 38.281 | 38.240 |
| 32 | FreeLIFE | 179.851 | 179.656 | 64.332 | 64.565 |
| 32 | MooNMD | 90.168 | 93.536 | 34.138 | 34.156 |
| 64 | TP2D | 52.153 | 53.847 | 29.118 | 29.120 |
| 64 | FreeLIFE | 158.610 | 160.125 | 58.695 | 58.308 |
| 64 | MooNMD | 99.160 | 99.993 | 28.751 | 28.742 |

At 64 cells per diameter the balanced run used 17 steps and the direct stress run used 87. Both start at 2.95 s. Reproduce with the final command below at `--cpd 64`, then repeat without `--surface-stress`. [64-cell controls, original contour digests and errors](artifacts/leg_hysing/surface_stress_terminal_64.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_capillary_work.py
python scripts/verify_facet_moment_curvature.py --pressure-step --surface-stress --vertices 4096
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --aligned-moment-curvature --surface-stress
```
