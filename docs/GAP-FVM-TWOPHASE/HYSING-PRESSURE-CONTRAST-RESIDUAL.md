# Distinguishing background, phase-correlated and local pressure discrepancies

Use [the paired three-second SI fields](HYSING-CURVATURE-STATE-REPLAY.md) on the 24-cell Hysing Case 2 mesh. Difference the native and restored pressures in Pa, then recover all statistics from the [independent pressure gauge regression](HYSING-CASE2-PHASE-PRESSURE-RESIDUALS.md). Remove the global pressure mean. Split the difference into its horizontal row means, the least-squares phase contrast times the within-row gas-fraction variation, and the orthogonal residual. Use the arithmetic average of the two gas fractions as a common predictor; interchanging the trajectories reverses the signed contrast while preserving all squared contributions. The three variances must sum to the original variance. This is a spatial decomposition, independent of which physical forces created the error.

| Component | RMS (Pa) | Variance share (%) | Maximum absolute value (Pa) |
|---|---:|---:|---:|
| row_background | 0.0491409 | 0.653305 | 0.245207 |
| phase_contrast | 0.0121608 | 0.0400085 | 0.0581013 |
| remaining | 0.605863 | 99.3067 | 19.535 |

[Signed coefficients, component energies and the original individual phase contrasts](artifacts/leg_hysing/case2_pressure_contrast_residual.json)

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_pressure_contrast_residual.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_residuals.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_pressure_contrast_residual.json
```
