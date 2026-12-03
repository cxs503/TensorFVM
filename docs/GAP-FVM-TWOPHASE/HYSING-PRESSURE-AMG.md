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
