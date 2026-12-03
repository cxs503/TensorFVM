# Hysing Case 1 input substitutions at the first field threshold crossings

Start two independent native and bubble-unit runs from the same at-rest disc. Use Case 1 (liquid/gas density 1000/100 kg/m³, viscosity 10/1 Pa·s, surface tension 24.5 N/m, gravity 0.98 m/s², initial diameter 0.5 m) and 16 cells per initial diameter. Use exact initial fractions, PLIC material momentum, height-parabola curvature, harmonic vertex viscosity, conservative stress and arithmetic pressure links. The input-replacement experiment samples steps 47, 56 and 58, which cross the fraction, velocity and pressure thresholds in the original half-second audit. Step 61 samples the maximum fraction difference of the half-second run.

At each chosen step run all eight combinations of SI and restored bubble-unit input fields in the SI solver. Mask bits 1, 2 and 4 replace incoming liquid fraction, both staggered velocities together and pressure respectively. Copy the current physical time and PLIC split-sweep parity. Rebuild density and viscosity after setting the fraction. Every corner uses the same step and a cold pressure solve. The SI-only corner must reproduce the uninterrupted SI fields bit for bit. At the largest discrepancy in each output field, keep that cell or face fixed across the eight corners. Average the signed change from replacing each input over the six possible orders (the Shapley allocation). The final term is the fully restored-input SI step minus the independently advanced bubble-unit output after conversion. Together these terms reconstruct the signed discrepancy. This allocation describes input sensitivity at specified locations and times. It does not identify a unique faulty solver operator.

| Step | Time (s) | Signed pressure discrepancy (Pa) | Incoming fraction (Pa) | Incoming velocity (Pa) | Incoming pressure (Pa) | Final conversion and single-step difference (Pa) |
|---:|---:|---:|---:|---:|---:|---:|
| 47 | 0.330880 | -1.066752e-05 | -6.244268e-06 | -4.423583e-06 | +3.297771e-10 | -5.684342e-14 |
| 56 | 0.394239 | -8.781702e-04 | -8.773978e-04 | -7.724107e-07 | -2.965332e-12 | +0.000000e+00 |
| 58 | 0.408319 | -1.652294e-03 | -1.614065e-03 | -3.822947e-05 | +2.518353e-10 | -5.684342e-14 |
| 61 | 0.429439 | -1.949037e-04 | -1.497108e-04 | -4.519382e-05 | +8.546976e-10 | +0.000000e+00 |

At step 58 the incoming fraction accounts for about 97.7% of the signed pressure discrepancy at the worst cell. At step 47 both the incoming fraction and velocity contribute to the first fraction crossing. Comparing physical accuracy requires external observations. The previously archived [half-second independent FEATFLOW comparisons](artifacts/leg_hysing/half_second_reference_base.json) give the signed rise-speed, centroid and contour-observable errors for this trajectory.

[All corner values, allocations and closure residuals](artifacts/leg_hysing/half_second_input_substitutions.json) · [Independent uninterrupted and common-state replays](artifacts/leg_hysing/unit_replay_base_16.json) · [SI field threshold crossings](artifacts/leg_hysing/half_second_units_base.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_unit_inputs.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/half_second_input_substitutions.json
```
