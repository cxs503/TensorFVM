# Variable-density pressure projection on the sealed Hysing grid

The CPU sealed-box solver accepts `TwoPhaseConfig(pressure_preconditioner="amg", ...)` with the existing `tensorfvm[amg]` extra. Its PCG iteration still applies the current variable-density MAC pressure operator, fixes mean pressure with the same rank-one gauge, and uses the existing stopping tolerance. The preconditioner constructs a classical Ruge–Stüben hierarchy on the horizontal and vertical face conductances. One positive diagonal addition grounds the auxiliary matrix. Each symmetric V-cycle acts on the mean-free part of the residual, and the inverse of the constant gauge eigenvalue acts on its mean. The hierarchy is built for the current solve. The default is Jacobi.

The manufactured pressure is cos(2πx/L)cos(πy/H), sampled at cell centres and shifted to zero mean. A discrete curl of a vertex streamfunction supplies a divergence-free MAC velocity with zero normal velocity at every wall. Adding the known pressure gradient times Δt/ρ at each interior face constructs the predictor. This gives independent exact pressure and velocity fields for the discrete projection. The discrete identity holds on each individual mesh, so this test measures algebraic error.

| Cells per bubble diameter | Case 1 iterations, Jacobi / AMG | Case 2 iterations, Jacobi / AMG | Case 2 max AMG pressure error (Pa) |
|---:|---:|---:|---:|
| 16 | 202 / 10 | 239 / 11 | 1.21×10⁻¹⁰ |
| 32 | 410 / 12 | 489 / 12 | 2.99×10⁻¹⁰ |
| 64 | 825 / 14 | 991 / 15 | 2.34×10⁻¹¹ |

At 64 cells per initial diameter the actual grid has 128 × 256 pressure cells. In Case 2 the density ratio is 1000. The maximum corrected-velocity error is 3.76×10⁻¹³ m/s with AMG. Across the first 12 coupled Case 2 steps at this resolution, the total number of pressure iterations drops from 11736 to 169. Measured full-step time decreases from 3.99 to 1.21 seconds on one CPU thread, including preconditioner construction. Peak differences over those steps are 5.56×10⁻¹⁶ in volume fraction, 4.60×10⁻¹⁴ m/s in face velocity and 2.43×10⁻⁹ Pa in pressure. Times depend on the machine and are recorded as observations. [Manufactured solutions and coupled runs](artifacts/leg_hysing/sealed_pressure_amg.json)

The SI and bubble-unit implementations of both cases at 8 and 16 cells per diameter also agree through 0.1 s. The maximum converted pressure difference over the four paired runs is 6.39×10⁻¹⁰ Pa. [Unit conversions, volume drift and sealed-boundary checks](artifacts/leg_hysing/sealed_pressure_amg_units.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_pressure_amg.py
python scripts/verify_hysing_units.py --duration .1 --mass-momentum --vof-scheme plic --harmonic-vertex --conservative-stress --pressure-preconditioner amg
python -m pytest -q tests/test_two_phase_pressure_amg.py
```

The full 3 s Case 2 runs retain the nominal Jacobi control's late observable values at both 16 and 32 cells per diameter. The largest endpoint difference across the two meshes is 1.16×10⁻¹⁴ m in centroid height and 2.05×10⁻¹⁴ m/s in rise speed. Across all three independent contour references, the largest change in skirt Jaccard is 5.53×10⁻¹². In particular the two 32-cell satellite loops still enclose only 1.36×10⁻⁶ m² each. For this case the faster pressure solve preserves the measured fragment deficit. [Full AMG face budgets, loop geometry and comparisons](artifacts/leg_hysing/late_drainage_amg.json) · [Jacobi control](HYSING-LATE-DRAINAGE.md)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_late_drainage.py /path/to/lethe --pressure-preconditioner amg
```

## Initial residual in a warm pressure solve

When a saved pressure correction is used as the next initial guess, the solver explicitly evaluates its residual with the current density field and boundary conditions. A residual within the PCG stopping tolerance returns immediately and records the measured norm. This also skips AMG construction for that solve.

On the Case 2 manufactured MAC problem, scaling the exact pressure by 1 + 10⁻¹² gives a nonzero initial residual within tolerance at 8, 16 and 32 cells per diameter. Both preconditioners accept it with zero iterations. The largest corrected velocity error is 4.97 × 10⁻¹⁴ m/s. Starting instead from 1.01 times the exact pressure requires 105, 222 and 453 Jacobi-preconditioned iterations or 7, 9 and 11 AMG-preconditioned iterations. These are manufactured initial guesses. [Residuals, exact-field errors and iteration counts](artifacts/leg_hysing/warm_pressure_control.json)

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_pressure_amg.py --cpd 8 16 32 --warm-start-control
python -m pytest -q tests/test_two_phase_pressure_amg.py tests/test_two_phase_adjoint_projection.py
~~~


## Pressure residual tolerance and breakup transport

The pressure correction uses PCG with the stopping norm
`max(1e-14, pressure_rtol * ||b||₂)`. The default relative tolerance
is 1e-10. The breakup driver applies its override at the 2 s warm start.
The pressure setting enters the subsequent checkpoint key. All branches
start from the same state and continue to 3 s using their common stable
time step within each run.

For a manufactured Case 2 projection on the 1 m × 2 m tank, prescribe a
mean-free pressure proportional to cos(2πx/Lx) cos(πy/Ly) with unit
amplitude in Pa. A discrete streamfunction gives a solenoidal reference
velocity; add the variable-density pressure gradient to construct the
tentative face velocity. Exact projection recovers the imposed pressure
and cancels the added velocity. At 32 cells per diameter with AMG,
tightening the relative tolerance from 1e-10 to 1e-12 takes 14 instead of
12 iterations and reduces the maximum velocity error from 6.97e-13 to
2.22e-15 m/s. The [18 manufactured measurements](artifacts/leg_hysing/pressure_tolerance_manufactured.json)
cover three tolerances, three meshes and two preconditioners.

In the rising-bubble experiment, the following rows use the branch that
reconstructs first moments at every step. Area drift is the largest
absolute change from 2 s over accepted observations. The speed column
integrates the RMS distance outside the three FEATFLOW trajectories.
The final column compares the cellwise gas fractions with the original
TP2D polygon at its published position.

| Cells per diameter | Relative tolerance | Steps | Peak divergence (1/s) | Peak area drift (m²) | Speed envelope RMS (mm/s) | TP2D contour error (cm²) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1e-10 | 22 | 1.539e-09 | 1.679e-12 | 40.3938 | 643.765 |
| 8 | 1e-12 | 22 | 7.446e-12 | 1.463e-14 | 40.3258 | 640.680 |
| 16 | 1e-10 | 57 | 4.817e-10 | 7.456e-13 | 6.9862 | 169.914 |
| 16 | 1e-12 | 57 | 4.628e-12 | 3.950e-14 | 6.9931 | 173.763 |
| 32 | 1e-10 | 120 | 1.514e-09 | 4.615e-13 | 2.0807 | 92.166 |
| 32 | 1e-12 | 120 | 1.247e-11 | 1.457e-14 | 2.1641 | 86.443 |

The manufactured solution verifies pressure and face velocity. On the coupled
meshes the area balance responds to pressure accuracy, while appreciable
errors in shape remain. [8-cell archive](artifacts/leg_hysing/pressure_tolerance_breakup_8.json)
[16-cell archive](artifacts/leg_hysing/pressure_tolerance_breakup_16.json)
and [32-cell archive](artifacts/leg_hysing/pressure_tolerance_breakup_32.json) include all three methods, all three contours and the reference file hashes.

Use the reference checkout in the [full breakup instructions](HYSING-FULL-BREAKUP-GRIDS.md).

```sh
python -m pip install -e '.[amg]' pytest
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_pressure_amg.py --cpd 8 16 32 --pressure-tolerances 1e-8 1e-10 1e-12
python -m pytest -q tests/test_two_phase_pressure_amg.py
REF=reference-ff/src/assets/files/bubble2
for n in 8 16 32; do
  for tol in 1e-10 1e-12; do
    python scripts/verify_hysing_moment_feedback.py "$REF" --cpd "$n" --start 2 --paired-phase \
      --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes \
      --compare-reconstructed-transport --feedback-pressure-rtol "$tol" --checkpoint-dir checkpoints > "$n-$tol.json"
  done
  python scripts/compare_hysing_pressure_tolerance.py "$n-1e-10.json" "$n-1e-12.json"
done
```


## Absolute residual in physical units

In the transient two-dimensional MAC projection, the pressure right-hand side is cell area times tentative velocity divergence divided by the step. Its unit is m²/s². The stopping threshold combines a relative term with an absolute floor. For a computational velocity base U, the same physical floor has numerical value 10⁻¹⁴/U². The pressure unit contains density, but the integrated right-hand side has no density factor.

Repeat both full-tank Hysing materials from rest to 0.02 s with length base 0.25 m, velocity base 2²⁰ m/s and density base 1024 kg/m³. Use exact disk fractions, material PLIC momentum, conservative stress, harmonic vertex viscosity and height-parabola curvature. The former floor mapped to 0.010995 m²/s² instead of 10⁻¹⁴ m²/s². The table compares SI and restored fields over all accepted steps. The final column uses the SI terminal speed against the independent TP2D reference.

| Case | Cells/diameter | Steps | Previous maximum Δp (Pa) | Corrected maximum Δp (Pa) | Corrected maximum Δvelocity (m/s) | SI speed − TP2D (mm/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 2 | 408.283 | 0 | 0 | -0.47706 |
| 1 | 16 | 3 | 2.82955 | 0 | 0 | -0.072932 |
| 2 | 8 | 5 | 0.925162 | 0 | 0 | -0.43551 |
| 2 | 16 | 18 | 75.7836 | 0 | 0 | -0.12146 |

The manufactured sealed MAC projection also checks a cold start and a warm start at 99% of the exact correction. Both units produce the same iteration count and recover the pressure to within 5 × 10⁻⁹ Pa. The separate SIMPLE pressure correction retains its own equation and tolerance.

[Previous pairs](artifacts/leg_hysing/projection_atol_units_before.json) · [Corrected pairs](artifacts/leg_hysing/projection_atol_units_after.json) · [TP2D, FreeLIFE and MooNMD reference errors](artifacts/leg_hysing/projection_atol_units_references.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_units.py --unit-scales .25 1048576 1024 --duration .02 --vof-scheme plic --exact-disc --material-momentum --curvature height_parabola --conservative-stress --harmonic-vertex --continue-on-step-mismatch --audit-fields --check-against "$d/projection_atol_units_after.json" >/tmp/projection-atol.json
python scripts/compare_hysing_shape_units.py /tmp/projection-atol.json reference-ff/src/assets/files/bubble2 --check-against "$d/projection_atol_units_references.json"
python -m pytest -q tests/test_two_phase_pressure_amg.py
```

To reproduce the previous behavior, use the same paired run in a checkout of the parent of the solver change with the previous-pair archive from this revision. The original external tables are identified in [the reference-data guide](HYSING-FEATFLOW.md).


## One-cell pressure link in the complete 48-cell Case 1 tank

Use 48 cells per initial diameter (96 × 192 cells in the full tank), PLIC material momentum and the nearest-frame height-parabola curvature. Integrate from the exact at-rest disk to 3 s in native SI units. Reconstruct liquid occupancy over a one-cell-width pressure strip on each interior face. The 2893 accepted steps yield the following direct comparisons to the original group tables and terminal contour polygons. Velocity and height RMS integrate from 0.01 to 3 s over the union of both sets of sample times.

| Group | Speed RMS (mm/s) | Terminal speed error (mm/s) | Height RMS (mm) | Three-second whole-domain Jaccard |
|---|---:|---:|---:|---:|
| TP2D | 0.25869 | -0.30075 | 0.61266 | 0.988359 |
| FreeLIFE | 0.36083 | -0.60599 | 1.45996 | 0.981776 |
| MooNMD | 0.25232 | -0.30603 | 0.33952 | 0.989892 |

The pooled speed RMS is 0.29484 mm/s, the three-reference RMS floor is 0.21662 mm/s and the solver-to-mean RMS is 0.20001 mm/s.

[Complete 48-cell trajectory](artifacts/leg_hysing/case1_finite_link48_history.json) · [Three-reference variance, including earlier grids](artifacts/leg_hysing/case1_pressure_link48_spread.json) · [Standard material values and external reference files](HYSING-FEATFLOW.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 1 --cpd 48 --end 3 --terminal-shape --pressure-link-width 1 --check-against "$d/case1_finite_link48_history.json" > /tmp/full48-pressure.json
python scripts/verify_hysing_trajectory_spread.py reference-ff/src/assets/files/bubble2 "$d/case1_three_grid_plic_pressure_histories.json" "$d/case1_finite_link48_history.json" --check-against "$d/case1_pressure_link48_spread.json"
```


## One-cell pressure link on a 128 × 256 mesh

Repeat the preceding complete tank with 64 cells per initial diameter and identical fluid properties, initial disk and face-density reconstruction. The integration reached 3 s in 5029 accepted steps. Over 0.01–3 s the pooled rise-speed RMS is 0.30299 mm/s, including a reference RMS floor of 0.21662 mm/s. The distance to the three-group mean is 0.21185 mm/s (48-cell value 0.20001 mm/s).

| Group | Speed RMS (mm/s) | Centroid RMS (mm) | Final contour Jaccard |
|---|---:|---:|---:|
| TP2D | 0.14860 | 0.31596 | 0.992366 |
| FreeLIFE | 0.48339 | 1.16392 | 0.986507 |
| MooNMD | 0.14025 | 0.05190 | 0.993676 |

[All accepted steps and terminal shape](artifacts/leg_hysing/case1_finite_link64_history.json) · [Five-grid error decomposition](artifacts/leg_hysing/case1_pressure_link64_spread.json)

Use the external reference checkout and environment above.

```sh
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 1 --cpd 64 --end 3 --terminal-shape --pressure-link-width 1 --check-against "$d/case1_finite_link64_history.json"
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/case1_three_grid_plic_pressure_histories.json" "$d/case1_finite_link48_history.json" "$d/case1_finite_link64_history.json" --check-against "$d/case1_pressure_link64_spread.json"
```

## Matched arithmetic and finite-strip controls through 64 cells per diameter

Use the same exact disk, full tank, height-parabola curvature, conservative stress, material advection and 3 s endpoint for both pressure-link densities. The largest mesh has 128 × 256 pressure cells. The table compares 0.01–3 s velocity errors to the three-group reference mean. The final columns are the three direct velocity RMS errors. All speeds in the table are in mm/s.

| Cells/diameter | Link | Steps | RMS to group mean | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|
| 8 | arithmetic | 151 | 4.76325 | 4.75929 | 4.79229 | 4.75285 |
| 8 | one cell | 151 | 3.22659 | 3.23931 | 3.23045 | 3.23178 |
| 16 | arithmetic | 427 | 1.82514 | 1.95033 | 1.58687 | 1.95249 |
| 16 | one cell | 427 | 1.71413 | 1.83834 | 1.48103 | 1.83917 |
| 32 | arithmetic | 1349 | 0.72935 | 0.83303 | 0.59743 | 0.82811 |
| 32 | one cell | 1348 | 0.50535 | 0.61328 | 0.39904 | 0.60955 |
| 48 | arithmetic | 2894 | 0.47202 | 0.55952 | 0.43657 | 0.55273 |
| 48 | one cell | 2893 | 0.20001 | 0.25869 | 0.36083 | 0.25232 |
| 64 | arithmetic | 5031 | 0.35234 | 0.42581 | 0.39584 | 0.41855 |
| 64 | one cell | 5029 | 0.21185 | 0.14860 | 0.48339 | 0.14025 |

[All accepted observations for the new arithmetic control](artifacts/leg_hysing/case1_arithmetic64_history.json) · [Five matched grid pairs and their final contour overlaps](artifacts/leg_hysing/case1_matched_pressure64.json)

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 1 --cpd 64 --end 3 --terminal-shape --check-against "$d/case1_arithmetic64_history.json"
```
