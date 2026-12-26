# Time weighting of viscous stress in the sealed MAC predictor

Set `implicit_viscous_stress=True` and `viscous_theta=0.5` for Crank–Nicolson stress. The method adds (1−θ)Δt L(uⁿ) to the explicit predictor momentum and solves with M−θΔt L. Both stresses use the same phase viscosities frozen at the predictor stage. The pressure projection, momentum advection and phase transport keep their existing time discretizations. The backward-Euler option uses θ = 1.

## Decay and stiffness controls

The smooth free-slip test has viscosity 0.1 m²/s and streamfunction sin(πx)sin(πy). For the frozen discrete viscous rate λ, the predicted amplification over one step is [1−(1−θ)λΔt]/[1+θλΔt]. On a 32 × 64 grid through 0.2 s, using 2, 4, 8 and 16 centred steps gives relative errors of −0.12855%, −0.03201%, −0.00799% and −0.00200% against exp(−λt). The error decreases fourfold per time-step halving as expected for this isolated stress operator. Comparison to the continuous-space solution also includes spatial discretization error.

The higher mode sin(4πx)sin(4πy) has a positive continuum amplitude of 0.001806 at 0.2 s. One centred step on the 16 × 32 grid gives −0.49990 while backward Euler gives +0.14289. The centred result reverses sign at this stiff step. Refining to four steps gives +0.000418 and +0.025616 respectively. The full Hysing runs require independent time refinement. Both physical cases pass the SI/bubble-unit comparison at 8 and 16 cells per diameter through 0.1 s. [Amplification, field errors and unit checks](artifacts/leg_hysing/centred_viscous_stress.json)

## Measured Hysing response

Both schemes compare with the same Lethe trajectory samples in SI units. Each entry gives the worst group mean absolute error for backward Euler / Crank–Nicolson. The flux-corrected PLIC momentum scheme and harmonic vertex viscosity are identical. The step factor multiplies each solver's own stable time step.

| Case | Cells per diameter | Step factor | Centroid MAE (mm), BE / CN | Speed MAE (mm/s), BE / CN |
|---:|---:|---:|---:|---:|
| 1 | 16 | 1 | 2.382 / 2.480 | 2.984 / 3.000 |
| 2 | 16 | 1 | 2.856 / 3.459 | 5.731 / 5.744 |
| 1 | 16 | 0.5 | 2.324 / 2.371 | 2.628 / 2.631 |
| 2 | 16 | 0.5 | 3.738 / 4.058 | 5.644 / 5.714 |
| 1 | 32 | 1 | 0.695 / 0.707 | 0.865 / 0.902 |
| 2 | 32 | 1 | 5.219 / 5.569 | 3.848 / 3.845 |
| 1 | 32 | 0.5 | 0.651 / 0.657 | 0.872 / 0.889 |
| 2 | 32 | 0.5 | 5.456 / 5.641 | 3.617 / 3.592 |
| 2 | 64 | 1 | 4.632 / 4.747 | 4.144 / 4.127 |

The centred runs below use the original drainage schedule and compare the physical gas region at 3 s with the three digitized reference skirts. [Backward-Euler geometry controls](HYSING-IMPLICIT-STRESS.md#terminal-gas-distribution-in-case-2)

| Cells per diameter | Step factor | Steps | TP2D | FreeLIFE | MooNMD |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 148 | 0.05633 | 0.12476 | 0.13277 |
| 16 | 0.5 | 288 | 0.04610 | 0.12435 | 0.09071 |
| 32 | 1 | 351 | 0.00000 | 0.00708 | 0.04778 |
| 32 | 0.5 | 700 | 0.00000 | 0.01185 | 0.01978 |
| 64 | 1 | 966 | 0.00000 | 0.00170 | 0.00000 |
| 64 | 0.5 | 1931 | 0.00000 | 0.00000 | 0.00000 |

## Reproduce

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ref=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json
python scripts/verify_hysing_implicit_stress.py --viscous-theta .5
for theta in 1 .5; do
  python scripts/verify_hysing_implicit_stress.py --cells 16 --steps 1 2 4 --mode 4 --viscous-theta "$theta"
done
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --flux-corrected-momentum --implicit-viscosity --viscous-theta .5
for factor in 1 .5; do
  for c in 1 2; do
    python -m tensorfvm.twophase_gap.hysing_trajectory "$ref" --case "$c" --cpd 16 32 64 --pressure amg --momentum plic_fct --implicit-viscosity --viscous-theta .5 --dt-factor "$factor"
  done
  python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --geometric-overlap --flux-corrected-momentum --implicit-viscosity --viscous-theta .5 --dt-factor "$factor"
done
~~~

### Two-stage implicit stress

The optional `--sdirk2` trajectory setting uses two implicit solves per
predictor with diagonal coefficient γ = 1 − 1/√2. Density, viscosity and
the nonviscous acceleration are frozen across the stages. The temporal
order measured here applies to the viscous predictor.

On a 16-cell MAC vortex the smooth-mode relative temporal error against
the semidiscrete exponential falls from 0.01555% to 0.00387% when the
step is halved from 0.05 to 0.025 s. For mode eight on 32 cells, a single
0.2 s step gives signed amplification −0.13870545 and maximum field error
below 4e−9 against the discrete stability function. The sign change limits
the accuracy of an underresolved stiff transient. Both Hysing cases pass
the SI versus bubble-unit comparison at 8 and 16 cells per diameter over
the initial 0.1 s.

In the Case 2 breakup comparison at 8 cells per diameter, all four branches
start at the same 2 s state and take 22 common steps to 3 s. The RMS rise
speed outside the three-code envelope falls from 37.850 to 36.912 mm/s
with native PLIC and from 43.302 to 41.773 mm/s with carried moments.
Terminal shape errors against the three reference codes increase for
native PLIC and decrease for carried moments. This coarse mesh alone
does not establish a preferred production integrator.

Reproduce the manufactured, units and breakup records with:

~~~sh
python scripts/verify_hysing_implicit_stress.py --cells 16 32 --steps 1 2 4 8 16 --sdirk2
python scripts/verify_hysing_implicit_stress.py --cells 16 32 --steps 1 2 4 8 16 --mode 8 --sdirk2
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --flux-corrected-momentum --sdirk2
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --compare-viscous-sdirk2
~~~

[Manufactured decay and unit checks](artifacts/leg_hysing/sdirk2_viscous_stress.json) ·
[Matched breakup histories and contour errors](artifacts/leg_hysing/breakup_sdirk2.json)

### Full trajectories from rest and iterative work

These runs start the bubble at rest and use divergence curvature. Each case
has 60 equally spaced observations from 0.05 to 3 s against TP2D, FreeLIFE
and MooNMD. Each error column is the largest group-specific mean absolute
error for the cell-centred observation. Iterations count only the viscous
CG solves, summed over both stages for SDIRK2.

| Case | Cells/diameter | Integrator | Steps | CG iterations | Height MAE (mm) | Rise-speed MAE (mm/s) |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 8 | Backward Euler | 151 | 1811 | 6.107 | 5.858 |
| 1 | 8 | SDIRK2 | 151 | 2414 | 6.595 | 5.531 |
| 1 | 16 | Backward Euler | 427 | 5971 | 2.937 | 2.799 |
| 1 | 16 | SDIRK2 | 427 | 7680 | 3.164 | 2.894 |
| 2 | 8 | Backward Euler | 71 | 1592 | 8.597 | 15.241 |
| 2 | 8 | SDIRK2 | 72 | 2391 | 7.480 | 15.881 |
| 2 | 16 | Backward Euler | 147 | 6685 | 2.729 | 5.699 |
| 2 | 16 | SDIRK2 | 146 | 9118 | 3.440 | 5.998 |
| 1 | 32 | Backward Euler | 1206 | 20425 | 1.077 | 0.583 |
| 1 | 32 | SDIRK2 | 1206 | 24114 | 1.173 | 0.579 |
| 2 | 32 | Backward Euler | 350 | 25511 | 4.947 | 3.618 |
| 2 | 32 | SDIRK2 | 351 | 30791 | 5.305 | 3.735 |

On the 16-cell grid SDIRK2 costs 29% more viscous CG iterations in Case 1
and 36% more in Case 2. Both height and speed errors increase. In the
separate matched 2–3 s breakup experiment on that grid, SDIRK2 reduces
the rise-speed envelope RMS from 6.813 to 6.701 mm/s for native PLIC and
from 6.580 to 6.568 mm/s for carried moments. All six terminal contour
comparisons worsen. The breakup experiment uses a different curvature
model and initialization from the full trajectories.

At 32 cells per diameter the matched breakup window spans 119 steps.
Switching from backward Euler to SDIRK2 increases the rise-speed envelope
RMS from 1.934 to 1.979 mm/s for native PLIC and from 0.843 to 0.965 mm/s
for carried moments. Native PLIC improves two of the three terminal contour
area errors, while carried moments increases all three. The small speed
gains at 16 cells therefore do not persist under refinement.

At 32 cells per diameter, Case 2 requires 20.7% more viscous CG iterations
with SDIRK2. Height MAE rises by 0.358 mm and speed MAE by 0.117 mm/s.
For Case 1 the speed MAE falls by only 0.004 mm/s while the height error
increases. The three-grid measurements support keeping backward Euler
as the standard implicit stress setting for these trajectories.

~~~sh
ref=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/featflow_trajectory_reference.json
for c in 1 2; do
  for integrator in --implicit-viscosity --sdirk2; do
    python -m tensorfvm.twophase_gap.hysing_trajectory "$ref" --case "$c" --cpd 8 16 32 --momentum plic_fct --pressure amg "$integrator"
  done
done
~~~

[Per-group errors, solve counts and reference hashes](artifacts/leg_hysing/from_rest_sdirk2_work.json)
