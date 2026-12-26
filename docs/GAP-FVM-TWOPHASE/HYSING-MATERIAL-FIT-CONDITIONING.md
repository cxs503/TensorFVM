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

## Extend the slip-fit comparison to three seconds

Keep the same two Hysing materials, initial disk, arithmetic pressure links, 8/16 cells per diameter, cold pressure solve and unit thresholds as in the preceding experiments. Compare τ = 0, 0.01 and 0.03. At a step-size mismatch only the last accepted time is compared with the independently tabulated FEATFLOW velocities. The maximum field discrepancies cover all accepted steps.

| τ | Case | Cells/diameter | Last accepted time (s) | Unit gate | Max fraction difference | Max velocity difference (m/s) | Max pressure difference (Pa) | Rise speed minus TP2D / FreeLIFE / MooNMD (mm/s) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 1 | 8 | 3.000000 | False | 4.288e-05 | 7.700e-05 | 1.341e-01 | -2.732 / -3.038 / -2.738 |
| 0 | 1 | 16 | 3.000000 | False | 8.551e-07 | 3.718e-05 | 2.212e-02 | +2.253 / +1.948 / +2.248 |
| 0 | 2 | 8 | 3.000000 | True | 5.022e-09 | 8.629e-09 | 1.096e-05 | -16.785 / -5.326 / -13.143 |
| 0 | 2 | 16 | 3.000000 | True | 6.380e-09 | 3.862e-08 | 1.390e-04 | -6.291 / +5.168 / -2.649 |
| 0.01 | 1 | 8 | 3.000000 | False | 5.599e-05 | 2.813e-04 | 2.644e-01 | -2.733 / -3.038 / -2.738 |
| 0.01 | 1 | 16 | 3.000000 | False | 5.341e-08 | 3.025e-07 | 2.513e-04 | +2.253 / +1.948 / +2.248 |
| 0.01 | 2 | 8 | 3.000000 | False | 2.822e-08 | 4.647e-09 | 1.421e-05 | -16.533 / -5.074 / -12.890 |
| 0.01 | 2 | 16 | 3.000000 | False | 5.422e-08 | 8.012e-08 | 4.709e-04 | -6.293 / +5.166 / -2.650 |
| 0.03 | 1 | 8 | 3.000000 | False | 2.235e-05 | 2.761e-04 | 2.592e-01 | -2.717 / -3.022 / -2.722 |
| 0.03 | 1 | 16 | 3.000000 | False | 2.516e-07 | 3.435e-06 | 4.868e-03 | +2.252 / +1.946 / +2.246 |
| 0.03 | 2 | 8 | 3.000000 | False | 5.628e-07 | 1.506e-07 | 4.253e-04 | -16.424 / -4.965 / -12.782 |
| 0.03 | 2 | 16 | 1.357523 | False | 8.234e-09 | 3.551e-08 | 1.958e-04 | -2.405 / -0.371 / +0.582 |

These tests measure consistency between unit systems. The final column independently measures the error in SI rise speed. Use the moving-contact results above to assess the separate cost in affine-marker accuracy.

[Combined summary](artifacts/leg_hysing/three_second_fit_summary.json) · [τ = 0.01 field audit](artifacts/leg_hysing/three_second_fit_001_units.json) · [τ = 0.01 reference comparisons](artifacts/leg_hysing/three_second_fit_001_references.json) · [τ = 0.03 field audit](artifacts/leg_hysing/three_second_fit_003_units.json) · [τ = 0.03 reference comparisons](artifacts/leg_hysing/three_second_fit_003_references.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for pair in "0.01 001" "0.03 003"; do
  set -- $pair
  python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --audit-fields --material-fraction-rms-floor "$1" --check-against "$d/three_second_fit_${2}_units.json" > "/tmp/fit-$2.json"
  python scripts/compare_hysing_shape_units.py "/tmp/fit-$2.json" reference-ff/src/assets/files/bubble2 --include-failed --check-against "$d/three_second_fit_${2}_references.json" || exit 1
done
```

A numeric gate failure returns exit code 1 and preserves the report for the reference comparison.


## Periodic shear-contact regression for the velocity envelope

A periodic gas band crosses a 16 × 16 grid. The transported marker velocities are +0.75 m/s in the gas and −0.25 m/s in the liquid. The verification driver intersects the independently sheared band with the grid and averages the two material momenta over each staggered dual cell. Hold the dimensionless geometric displacement and fluxes fixed. Represent the same marker velocities in m/s and in units of 2¹²⁰ m/s. This deliberately large, exactly representable base isolates the dimensions of the bound on the extrapolated velocities.

The former limiter imposed a dimensionless machine-epsilon-squared floor on a velocity difference. The production limiter now divides the available margin by the excursion only when the unconstrained extrapolation crosses its velocity bound. In the table, each maximum covers both periodic staggered components and includes the seam.

| Shear axis | Density ratio | Profile | Old max velocity error (m/s) | Corrected max velocity error (m/s) |
|---:|---:|---|---:|---:|
| 0 | 1 | sine | 0.0544659 | 8.32667e-16 |
| 0 | 1 | opposed | 0.0989775 | 8.88178e-16 |
| 0 | 1000 | sine | 0.72937 | 1.11133e-13 |
| 0 | 1000 | opposed | 0.828087 | 3.63598e-15 |
| 1 | 1 | sine | 0.1368 | 7.21645e-16 |
| 1 | 1 | opposed | 0.0829567 | 8.32667e-16 |
| 1 | 1000 | sine | 0.904592 | 2.22045e-13 |
| 1 | 1000 | opposed | 0.145862 | 2.7478e-15 |

All eight restored records equal the native SI control, including the geometric fraction errors. Physical validation of a rising bubble additionally requires the trajectory and reference comparisons in [the Hysing units study](HYSING-OBSERVABLE-UNITS.md).

[Former limiter](artifacts/leg_hysing/contact-unit-limiter-before.json) · [Corrected limiter](artifacts/leg_hysing/contact-unit-limiter-after.json) · [SI control](artifacts/leg_hysing/contact-unit-limiter-si.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_shear_material_contact.py --cells 16 --velocity-unit 1.329227995784916e36 | diff "$d/contact-unit-limiter-after.json" -
python scripts/verify_shear_material_contact.py --cells 16 | diff "$d/contact-unit-limiter-si.json" -
python -m pytest -q tests/test_dual_momentum_flux.py
```

The pre-fix data used the same verification driver with the material transport module from commit `070b61e35dceefd6943287bbba5efc4e6ac3442d`.
