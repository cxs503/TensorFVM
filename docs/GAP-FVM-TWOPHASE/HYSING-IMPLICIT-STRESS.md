# Backward-Euler integration of full viscous stress

TensorFVM can integrate the normal and shear stresses together in a sealed rectangular MAC predictor. With the phase field frozen at the predictor stage, the equation for the new face velocity is (M − Δt L)w = M b. M contains the face densities, L is the discrete divergence of the symmetric Newtonian stress and b contains the explicit momentum and body-force increments and pressure gradient. The solve uses conjugate gradients with the diagonal of M − Δt L. Fixed normal wall velocities, free-slip sides and tangential lid tractions use the same stress stencil as the explicit predictor. Pressure projection follows the viscous solve. Enable the option with `implicit_viscous_stress=True` and `conservative_viscous_stress=True` or with `--implicit-viscosity` in the SI trajectory command. The default stress integration is explicit.

## Vortex decay and variable material controls

The analytical vortex has streamfunction sin(πx) sin(πy), free-slip walls and kinematic viscosity 0.1 m²/s. Advection, gravity and surface tension are disabled. At 0.2 s its continuum amplitude relative to the release is exp(−0.2 × 0.2π²). On the 32 × 64 grid, 2, 4, 8 and 16 backward-Euler steps give continuum amplitude errors of 3.537%, 1.875%, 0.978% and 0.511%. The largest step is 81.92 times the explicit stability estimate. Across the three grids, the maximum component error against the exact discrete backward-Euler eigenmode is below 2.1 × 10⁻¹¹ m/s.

A separate rectangular-grid regression assembles the kinetic mass and viscous dissipation matrices from individual cell and vertex strains, including half-cell lid tractions. The matrix-free result agrees with a dense direct solve for a variable-density, variable-viscosity mixture. Both Hysing material cases pass the SI-to-bubble-unit field comparison through 0.1 s at 8 and 16 cells per diameter. [Vortex histories, unit checks and benchmark errors](artifacts/leg_hysing/implicit_stress.json)

## Hysing trajectory accuracy and step cost

All runs use flux-corrected PLIC momentum, Youngs reconstruction and AMG pressure projection. Each column gives the largest of the independent groups' mean absolute errors, computed separately for each observable using all the original SI reference times. Case 1 uses H and ZKR. Case 2 uses TP2D, FreeLIFE and MooNMD. Step counts extend through the step enclosing the last reference time. [Reference curves](artifacts/leg_hysing/hysing_trajectory_reference.json) · [All signed sample errors](artifacts/leg_hysing/implicit_stress_trajectory.csv)

| Case | Cells per diameter | Stress integration | Step factor | Steps | Centroid MAE (mm) | Rise-speed MAE (mm/s) |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 8 | explicit | 1 | 150 | 6.613 | 5.574 |
| 1 | 8 | implicit | 1 | 150 | 5.772 | 6.188 |
| 1 | 8 | implicit | 0.5 | 300 | 5.414 | 5.990 |
| 1 | 16 | explicit | 1 | 424 | 2.578 | 3.076 |
| 1 | 16 | implicit | 1 | 424 | 2.382 | 2.984 |
| 1 | 16 | implicit | 0.5 | 847 | 2.324 | 2.628 |
| 1 | 32 | explicit | 1 | 1338 | 0.707 | 0.935 |
| 1 | 32 | implicit | 1 | 1197 | 0.695 | 0.865 |
| 1 | 32 | implicit | 0.5 | 2394 | 0.651 | 0.872 |
| 1 | 64 | implicit | 1 | 3386 | 1.005 | 1.115 |
| 2 | 8 | explicit | 1 | 776 | 8.949 | 21.376 |
| 2 | 8 | implicit | 1 | 71 | 8.260 | 14.754 |
| 2 | 8 | implicit | 0.5 | 140 | 8.234 | 17.446 |
| 2 | 16 | explicit | 1 | 3007 | 4.480 | 5.349 |
| 2 | 16 | implicit | 1 | 147 | 2.856 | 5.731 |
| 2 | 16 | implicit | 0.5 | 286 | 3.738 | 5.644 |
| 2 | 32 | explicit | 1 | 11881 | 5.761 | 3.508 |
| 2 | 32 | implicit | 1 | 350 | 5.219 | 3.848 |
| 2 | 32 | implicit | 0.5 | 697 | 5.456 | 3.617 |
| 2 | 64 | implicit | 1 | 965 | 4.632 | 4.144 |
| 2 | 64 | implicit | 0.5 | 1929 | 4.688 | 4.215 |

## CPU cost to 0.5 s in Case 2

Each solver advances exactly to 0.5 s. Times are mean process CPU seconds on one thread, excluding initialization and reference observation. Two runs per option use reversed order after warming up both paths. The pressure projection, interface transport and flux-corrected momentum are enabled in every step.

| Cells per diameter | Steps, explicit / implicit | CPU seconds, explicit / implicit | CPU time ratio |
|---:|---:|---:|---:|
| 8 | 126 / 9 | 1.430 / 0.141 | 10.16 |
| 16 | 496 / 21 | 8.926 / 0.595 | 15.01 |
| 32 | 1969 / 57 | 68.918 / 3.339 | 20.64 |

## Terminal gas distribution in Case 2

Skirt Jaccard is the common gas area divided by the union area below y = 0.8125 m at 3 s. The three digitized reference regions are integrated independently. The reduced implicit steps use the indicated fraction of the stable step throughout. The contour comparisons use the scheduled observation times of the drainage benchmark. Agreement of bulk trajectories alone cannot resolve the satellite positions.

| Cells per diameter | Explicit or implicit step factor | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|
| 16 | explicit | 0.11336 | 0.09148 | 0.02302 |
| 16 | 1 | 0.05178 | 0.13392 | 0.13136 |
| 16 | 0.5 | 0.04482 | 0.14069 | 0.08186 |
| 32 | explicit | 0.01943 | 0.01301 | 0.00812 |
| 32 | 1 | 0.00000 | 0.01164 | 0.05799 |
| 32 | 0.5 | 0.00000 | 0.01372 | 0.03382 |
| 32 | 0.25 | 0.00000 | 0.01199 | 0.02125 |
| 64 | 1 | 0.00000 | 0.00000 | 0.00000 |
| 64 | 0.5 | 0.00000 | 0.00000 | 0.00000 |
| 64 | 0.25 | 0.00021 | 0.00043 | 0.00022 |

## Reproduce

From the repository root, use the CPU AMG extra and the pinned Lethe checkout identified by the reference files.

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json
python scripts/verify_hysing_implicit_stress.py
python scripts/verify_hysing_implicit_stress.py --timing
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --flux-corrected-momentum --implicit-viscosity
for c in 1 2; do
  python -m tensorfvm.twophase_gap.hysing_trajectory "$ref" --case "$c" --cpd 8 16 32 --pressure amg --momentum plic_fct
  for factor in 1 .5; do
    python -m tensorfvm.twophase_gap.hysing_trajectory "$ref" --case "$c" --cpd 8 16 32 64 --pressure amg --momentum plic_fct --implicit-viscosity --dt-factor "$factor"
  done
done
for factor in 1 .5 .25; do
  python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --geometric-overlap --flux-corrected-momentum --implicit-viscosity --dt-factor "$factor"
done
python -m pytest -q tests/test_hysing_wall_momentum.py tests/test_hysing_gate.py tests/test_two_phase_pressure_amg.py
~~~
