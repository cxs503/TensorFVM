# Conditioning the material velocity fit in moving contacts and Hysing flow

The optional `material_fraction_rms_floor` in the material-momentum PLIC scheme limits inferred gas–liquid slip in locally weak fits. It uses eight neighbours of each staggered velocity. For differences from the central value in gas mass fraction and velocity, let F and V be the sums of their respective squares and C their inner product. The unbounded slip slope is C/F. With floor τ, the denominator becomes F + 8τ²(1 − C²/(FV)). An exactly affine velocity–mass-fraction relation retains the unregularized slope to roundoff. Recombining the two reconstructed velocities preserves mixture momentum, and both remain bounded by the observed velocity envelope. The default τ = 0 uses the original fit.

Use the SI and bubble-unit setup in [the Hysing units benchmark](HYSING-OBSERVABLE-UNITS.md), Case 1 with 16 cells per initial diameter, arithmetic pressure links and geometric PLIC transport. Measure maximum field differences through 0.5 s and compare terminal gas rise velocity to the three original FEATFLOW histories. Independently translate a gas rectangle at 31° for 0.13 time units with density ratio 1000 and exact space-time fluxes. Use 24² and 48² grids and both staggered placements. The jump marker has constant velocity in each phase. The affine marker has a linear velocity gradient inside the rectangle; integrate its exact momentum using cell intersection areas and centroids. Report the sum of absolute errors divided by total analytic marker momentum.

| τ | Half-second unit gate | Max fraction difference | Max velocity difference (m/s) | Speed minus TP2D (mm/s) | Largest relative jump L1, both grids | Largest affine L1 at 24² / 48² |
|---:|---|---:|---:|---:|---:|---:|
| 0 | False | 2.822e-07 | 6.417e-07 | +1.4668 | 5.316e-12 | 0.07539 / 0.02973 |
| 0.0001 | False | 6.847e-08 | 2.662e-07 | +1.4668 | 8.431e-12 | 0.07539 / 0.02973 |
| 0.001 | False | 1.704e-07 | 4.309e-07 | +1.4668 | 8.431e-12 | 0.07529 / 0.02966 |
| 0.003 | False | 2.216e-07 | 5.323e-07 | +1.4668 | 8.431e-12 | 0.07577 / 0.02930 |
| 0.01 | False | 3.865e-08 | 1.804e-07 | +1.4668 | 8.431e-12 | 0.09833 / 0.03699 |
| 0.03 | True | 3.701e-11 | 9.211e-11 | +1.4669 | 8.431e-12 | 0.15025 / 0.08359 |
| 0.1 | True | 3.385e-11 | 5.878e-11 | +1.4695 | 8.431e-12 | 0.20686 / 0.12909 |

With τ = 0.03, 4 of the four Case 1/2 and 8/16-cell pairs pass the half-second unit checks. The first passing floor in this sampled Case 1 sweep is 0.03. It reduces the conversion error while increasing the analytic affine-marker error on both grids. This supports using the fit as an opt-in experiment. A parameter choice for a general flow requires further validation.

[Seven independently reproducible floor settings, analytic results and group reference hashes](artifacts/leg_hysing/mass_fraction_conditioning_sweep.json) · [Four coupled half-second unit pairs](artifacts/leg_hysing/conditioned_material_half_second_units.json) · [Independent velocity, shape and position references](artifacts/leg_hysing/conditioned_material_half_second_reference.json)

Use the pinned FEATFLOW checkout in the units benchmark. Run the following from the repository root.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_material_fit_conditioning.py reference-ff/src/assets/files/bubble2 --check-against "$d/mass_fraction_conditioning_sweep.json"
python scripts/verify_hysing_units.py --duration .5 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --audit-fields --material-fraction-rms-floor .03 --check-against "$d/conditioned_material_half_second_units.json"
python scripts/compare_hysing_shape_units.py "$d/conditioned_material_half_second_units.json" reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/conditioned_material_half_second_reference.json"
```
