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
