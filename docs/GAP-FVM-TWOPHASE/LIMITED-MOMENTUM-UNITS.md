# Unit covariance of limited MAC momentum advection

On a one-metre square prescribe u = s(1+x)³ and v = −s(1+y)³ in m/s, using coordinates in metres and s = ±1. Both velocity components are independent of the transverse coordinate, so the exact convective acceleration components in m/s² are 3(1+x)⁵ and 3(1+y)⁵. This manufactured operator test checks the limited second-order momentum predictor on both staggered grids. It omits boundary faces without a complete second-neighbour stencil. The Hysing material-momentum integration uses a separate transport option.

Use speed bases of 1, 0.7 and 2¹¹² m/s with length fixed at 1 m. Multiply computational acceleration by the squared speed base to restore SI. The very large binary base is a stress test of the arithmetic: the prescribed physical velocities are identical in every run. Previously a fixed cutoff of 10⁻³⁰ on the numerical slope turned off the correction. The updated limiter works with a bounded ratio of the slope magnitudes and retains the upwind fallback at a sign change.

| Cells per side | Maximum analytic error before at 2¹¹² (m/s²) | Maximum analytic error after at 2¹¹² (m/s²) | Restored minus native after at 2¹¹² (m/s²) |
|---:|---:|---:|---:|
| 16 | 2.343178 | 0.128715 | 0 |
| 32 | 1.328210 | 0.035512 | 0 |
| 64 | 0.706075 | 0.009315 | 0 |

Both velocity orientations give the same maximum across components. At the ordinary 0.7 m/s speed base the maximum absolute difference from native acceleration over the three grids is below 8.0 × 10⁻¹³ m/s². The finite-mesh error in the table is measured against the derivative of the prescribed field.

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_limited_momentum_units.py --check-against "$d/limited_momentum_units_after.json"
python -m pytest -q tests/test_momentum_advection_order.py tests/test_dual_momentum_flux.py
```

For the baseline, the same driver was run against the solver at commit `dcefa398`. The maximum error uses all eligible axial faces and both velocity components.

[Original 18 configurations](artifacts/leg_hysing/limited_momentum_units_before.json) · [Corrected 18 configurations](artifacts/leg_hysing/limited_momentum_units_after.json)
