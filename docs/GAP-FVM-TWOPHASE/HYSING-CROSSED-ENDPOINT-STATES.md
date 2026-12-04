# Crossed phase and velocity fields after independent Hysing unit histories

Reproduce the [24-cell SI and converted-unit endpoints](HYSING-CASE2-UNIT-ENDPOINT-GROWTH-24.md) to 1 and 3 s. First check the full pressure discrepancy against the independent archive. Reinitialize both phase fractions and both velocity fields in the same SI solver, using each of the four pairings. Apply a 0.1 ms step at a common time. Restore the jointly converted input to its native unit system for a fifth trial. The total-pressure solver resets pressure before computing the predictor; this experiment uses a common next step for every pairing.

Relative to the all-SI input, the phase-only and velocity-only changes each hold the other field fixed. Subtract both from the joint input response to obtain their nonlinear interaction. The unit term compares the same joint input in both unit systems. These four signed fields sum pointwise to the measured total. Centered RMS values need not add. The covariance shares are each centered contribution times the centered total, averaged over the mesh and divided by the total variance. They sum to one when the total has nonzero variance and can have either sign. These are one-step responses to a pre-existing history difference; the experiment cannot locate its initial cause.

| Prior time (s) | Contribution | Centered RMS (Pa) | Centered max (Pa) | Covariance share |
|---:|---|---:|---:|---:|
| 1 | phase_only | 4.573032e-09 | 9.671707e-08 | 0.172854 |
| 1 | velocity_only | 1.12179e-08 | 1.713246e-07 | 0.827272 |
| 1 | interaction | 1.002897e-09 | 4.674487e-09 | -0.0107534 |
| 1 | unit_on_same_state | 3.152123e-10 | 1.662376e-09 | 0.0106279 |
| 1 | total | 1.248771e-08 | 2.251392e-07 | — |
| 3 | phase_only | 0.5997613 | 18.14611 | 0.96481 |
| 3 | velocity_only | 0.1152758 | 3.506749 | 0.0319315 |
| 3 | interaction | 0.002206317 | 0.06352957 | 0.00325868 |
| 3 | unit_on_same_state | 4.931778e-10 | 2.132342e-09 | 3.06548e-11 |
| 3 | total | 0.6103865 | 19.09721 | — |

[case2_crossed_state_1s](artifacts/leg_hysing/case2_crossed_state_1s.json) · [case2_crossed_state_3s](artifacts/leg_hysing/case2_crossed_state_3s.json)

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_crossed_endpoint_state.py "$d/case2_unit_endpoint_growth_24.json" --duration 1 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_state_1s.json
python scripts/verify_hysing_crossed_endpoint_state.py "$d/case2_unit_endpoint_growth_24.json" --duration 3 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_state_3s.json
```
