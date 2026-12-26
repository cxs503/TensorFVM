# Pressure-projected contributions to early Case 2 rise

Between the TP2D speed samples at 0.245 and 0.498 s the reference gains 0.091 m/s. TensorFVM gains 0.091874 m/s at 16 cells per diameter and 0.091529 m/s at 32. The computed speeds are already low at the beginning of this interval. Refinement increases the viscous retardation, but the changes in gravity and momentum transport largely offset it. These are additive contributions on the coupled trajectory; removing a force from an evolving simulation would also change that trajectory. [Published speed samples](artifacts/leg_hysing/hysing_trajectory_reference.json) · [Errors at each sample](HYSING-SUBCELL-OBSERVABLES.md)

| Contribution to gas-mean speed (m/s), 0.245–0.498 s | 16 cells | 32 cells | Fine minus coarse |
|---|---:|---:|---:|
| Gravity after pressure projection | +0.155118 | +0.156560 | +0.001442 |
| Viscous stress after projection | −0.040535 | −0.045204 | −0.004669 |
| Capillary force after projection | +0.000003 | −0.000009 | −0.000011 |
| PLIC momentum transport after projection | −0.011456 | −0.008746 | +0.002710 |
| Change of gas weights on the old velocity | −0.011255 | −0.011072 | +0.000183 |
| Total gain | +0.091874 | +0.091529 | −0.000346 |

Over the common 0.476–0.498 s window the projected viscous contributions are −0.004055, −0.004541 and −0.004736 m/s at 16, 32 and 64 cells. The momentum-transport contributions are −0.001662, −0.001395 and −0.001206 m/s. The net increases are 0.005261, 0.005094 and 0.005170 m/s. The refinement trend of the net acceleration depends on the time interval. [Integrated transfers and closure residuals](artifacts/leg_hysing/early_projected_impulses.json)

## Projection and verification

The phase-first update advects gas before projecting momentum, so the diagnostic uses the updated density and gas weights for the acceleration terms. Changing the gas weights on the old velocity gives a separate, exactly computable contribution. All five predictor terms use the same discrete variable-density projection. The old pressure gradient projects to zero up to solve tolerance. The calculation also retains the small reprojection of the incoming velocity. Each accepted increment is accumulated over its overlap with the specified time interval.

The sealed solver exposes `projected_velocity_weights(weight_u, weight_v)`. It applies the transpose of the MAC projection on free faces using one pressure solve. For face density matrix M the projection P is orthogonal in the mass inner product, giving Pᵀw = M P M⁻¹w. The resulting weights can be applied to each predictor increment by a dot product. Tests cover a 1000:1 density jump on rectangular cells, wall-normal weights, arbitrary scaling, warm-start preservation, and an independent two-fluid buoyancy potential at rest. At 15 sampled steps, individual contributions agree with separate direct projections within 3.46×10⁻¹⁰ m/s². The direct vector sum reproduces the accepted face acceleration within 2.85×10⁻⁹ m/s². The five integrated gas-speed balances close within 4.1×10⁻¹⁴ m/s. [Raw and projected sample balances](artifacts/leg_hysing/early_projected_forces.json) · [Independent closed-box impulse](HYSING-INITIAL-BUOYANCY.md)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_force_balance.py
python scripts/verify_hysing_force_balance.py --cpd 64 --times .475
python scripts/verify_hysing_force_balance.py --interval .245 .498
python scripts/verify_hysing_force_balance.py --cpd 16 32 64 --interval .476 .498
python -m pytest -q tests/test_two_phase_adjoint_projection.py
```

## From rest to the first TP2D speed measurement

The published speed at 0.245 s is 0.139 m/s. Integrating from zero initial velocity gives 0.136920, 0.136611 and 0.136257 m/s at 16, 32 and 64 cells per diameter. Over this interval the projected viscous contribution becomes more negative under both refinements. To locate this change, the calculation transposes the discrete stress divergence onto the projected gas-speed weights. It sums the resulting signed contributions at the native normal-stress cells and shear vertices. At vertices the arithmetic mean of the four adjoining fractions determines the phase label; the lid is extended by its adjacent fraction. Values within 10⁻¹² of a pure phase count as pure. Liquid-labelled locations can lie immediately next to the interface.

| Impulse through 0.245 s (m/s) | 16 cells | 32 cells | 64 cells |
|---|---:|---:|---:|
| Projected gravity | +0.154745 | +0.156080 | +0.156480 |
| All projected viscous stress | −0.016160 | −0.018374 | −0.019396 |
| Viscous contribution at liquid locations | −0.014657 | −0.017406 | −0.018827 |
| Viscous contribution at mixed locations | −0.001255 | −0.000757 | −0.000391 |
| Viscous contribution at gas locations | −0.000248 | −0.000211 | −0.000178 |
| Shear alone at liquid locations | −0.005435 | −0.007209 | −0.008165 |

The liquid contribution increases in magnitude by 0.001421 m/s between 32 and 64 cells, including 0.000956 m/s from shear. The mixed contribution decreases in magnitude by 0.000366 m/s. These figures localize a refinement difference in the computed fields. The independent Hysing curves constrain the total speed but do not provide the individual stresses. [All nine stress contributions, projected forces and integral closure](artifacts/leg_hysing/projected_initial_stresses.json)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_force_balance.py --cpd 16 32 64 --interval 0 .245 --local-stress
```


## Projecting force weights with interface-resolved pressure density

Use both published circular bubbles at rest and keep the exact disk, PLIC material transport, conservative stress, harmonic vertex viscosity and nearest-frame height-parabola curvature. At release and at the following accepted step, measure each force's contribution to the gas-volume-weighted vertical acceleration in two ways. The forward method solves the pressure equation for each predictor term and averages its corrected acceleration. The transpose method solves once for the gas-speed weights, then takes a dot product with each unprojected term. A compatible projection has Pᵀ = M P M⁻¹ on free faces; both copies of M must use the pressure link's actual density. The momentum and viscous accelerations still use their own dual-volume masses. The continuum reference for gravity at rest is the independent circular two-fluid transmission potential with the sealed tank's wall conditions.

| Case | Cells/diameter | Pressure link | Peak forward/transpose difference before (m/s²) | After (m/s²) | Computed gravity − potential at release (m/s²) |
|---:|---:|---|---:|---:|---:|
| 1 | 8 | arithmetic | 1.187e-11 | 1.187e-11 | -0.04276 |
| 1 | 8 | 0.0 | 0.082927 | 4.8195e-11 | -0.041058 |
| 1 | 8 | 0.5 | 0.079823 | 3.1204e-11 | -0.040946 |
| 1 | 8 | 1.0 | 0.049765 | 2.3974e-11 | -0.038999 |
| 1 | 16 | arithmetic | 1.4182e-11 | 1.4182e-11 | -0.017674 |
| 1 | 16 | 0.0 | 0.059872 | 8.5615e-11 | -0.020826 |
| 1 | 16 | 0.5 | 0.043097 | 6.5324e-11 | -0.019477 |
| 1 | 16 | 1.0 | 0.023281 | 3.9134e-11 | -0.017419 |
| 2 | 8 | arithmetic | 3.5908e-10 | 3.5908e-10 | -0.023868 |
| 2 | 8 | 0.0 | 8.4774 | 3.2668e-10 | -0.037615 |
| 2 | 8 | 0.5 | 3.0987 | 1.084e-10 | -0.02598 |
| 2 | 8 | 1.0 | 0.63455 | 4.9062e-11 | -0.020728 |
| 2 | 16 | arithmetic | 6.7117e-11 | 6.7117e-11 | -0.0056272 |
| 2 | 16 | 0.0 | 8.3568 | 6.1452e-10 | -0.021091 |
| 2 | 16 | 0.5 | 1.9457 | 2.2829e-10 | -0.0091344 |
| 2 | 16 | 1.0 | 0.050353 | 2.174e-10 | -0.0053216 |

Across the 32 accepted steps in this experiment, the largest single-term disagreement decreased from 8.4774 to 6.15 × 10⁻¹⁰ m/s². The largest corrected acceleration budget closure error was 3.18 × 10⁻¹⁰ m/s². The continuum gravity discrepancy in the last column includes grid and geometry error; an algebraically accurate transpose can still have a nonzero continuum discrepancy.

[Corrected component and potential comparisons](artifacts/leg_hysing/plic_link_adjoint_after.json) · [Baseline with arithmetic transpose weights](artifacts/leg_hysing/plic_link_adjoint_before.json) · [Independent transmission potential](HYSING-INITIAL-BUOYANCY.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_link_adjoint.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_link_adjoint_after.json
python -m pytest -q tests/test_two_phase_adjoint_projection.py tests/test_two_phase_projection_operator_matrix.py
```


## Deceleration after the first speed maximum in Case 1

Use the standard full tank and integrate from the at-rest exact disk. Compare arithmetic and one-cell-wide pressure links with PLIC material momentum, nearest-frame height-parabola curvature, conservative stress and harmonic vertex viscosity. For the window 0.95–1.5 s, integrate the corrected projected acceleration contributions and the changing gas-fraction weights over each accepted interval, using only its overlap with the window. Independently interpolate both endpoints in the archived uninterrupted SI trajectories and the three original reference velocity series. The reference velocity changes are −23.007 (TP2D), −22.794 (FreeLIFE) and −22.950 (MooNMD) mm/s.

| Cells/diameter | Pressure link | Δrise speed (mm/s) | Gravity | Viscosity | Capillarity | Advection | Gas-weight change | Δspeed − TP2D |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | arithmetic | -16.9237 | +186.5542 | -93.6732 | +38.8245 | -53.1688 | -95.4604 | +6.0833 |
| 8 | one cell | -19.3170 | +188.7863 | -95.9156 | +39.7325 | -54.2635 | -97.6567 | +3.6900 |
| 16 | arithmetic | -22.7155 | +196.4234 | -113.2312 | +47.8950 | -54.2211 | -99.5815 | +0.2915 |
| 16 | one cell | -22.5423 | +197.3365 | -114.6446 | +47.5571 | -53.5148 | -99.2764 | +0.4647 |
| 32 | arithmetic | -23.2561 | +201.6115 | -122.4887 | +49.2323 | -52.6113 | -98.9999 | -0.2491 |
| 32 | one cell | -22.8995 | +201.8970 | -123.4720 | +48.5943 | -51.6476 | -98.2711 | +0.1075 |

All impulse columns are in mm/s. The previous-pressure and old-velocity projection terms are retained in the [complete budgets](artifacts/leg_hysing/case1_postpeak_pressure_impulses.json). Across these six runs, the largest difference between the integrated budget and the measured change is below 3 × 10⁻¹² m/s. The change in rise speed sums large opposing contributions, including the change in the gas fraction used to weight the observable. [Matched native trajectories](artifacts/leg_hysing/case1_three_grid_plic_pressure_histories.json) · [Reference files and unit conventions](HYSING-FEATFLOW.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_postpeak_impulse.py reference-ff/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_postpeak_pressure_impulses.json
```
