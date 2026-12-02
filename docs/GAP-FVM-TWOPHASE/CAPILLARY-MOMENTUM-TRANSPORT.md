# Capillary-wave momentum transport

## Work across the velocity-first projection stages

The original 5 mm mode on 20 columns evolves for three analytical periods under surface tension with gravity set to zero. Each time step records the change in MAC kinetic energy during prediction, pressure correction and the update of phase density at fixed velocity. Surface energy comes from the column-height graph. All entries give cumulative energy changes as a percentage of the initial resolved energy. [Unrounded measurements in J/m](artifacts/capillary_stage_energy.json)

| Rows | Viscosity | Predictor | Pressure correction | Phase density | Surface | Net |
|---:|---|---:|---:|---:|---:|---:|
| 30 | inviscid | +56.11% | -0.04% | -15.06% | -55.85% | -14.84% |
| 30 | physical | +54.37% | -0.04% | -13.92% | -55.47% | -15.06% |
| 120 | inviscid | +91.98% | -0.30% | -65.25% | -96.14% | -69.70% |
| 120 | physical | +88.31% | -0.29% | -66.34% | -94.14% | -72.46% |
| 240 | inviscid | +92.49% | -0.57% | -66.68% | -97.65% | -72.42% |
| 240 | physical | +82.56% | -0.52% | -69.97% | -88.86% | -76.79% |

The density update is the largest negative kinetic contribution on all three inviscid meshes. At 240 rows, its change alone accounts for about 92% of the net energy loss. The pressure correction is below 1% of initial energy on that mesh. The predictor includes old pressure and surface force, so its positive work should be read together with surface-energy change. The stage sum agrees with the independently sampled initial-to-final change to within 10⁻¹⁵ J/m in all six runs.

## Sealed-lid transport comparison

The closed tank uses impermeable sidewalls and a rigid lid 0.5 m above the undisturbed liquid surface. The original atmospheric tank and the sealed velocity-first control use identical densities, interface transport and spatial resolution. The sealed control enforces PLIC compression throughout the domain. These paired controls make it possible to test the phase-first mass–momentum scheme already used for Hysing. Viscosities are zero in this comparison. [Computed wave histories](artifacts/capillary_sealed_momentum.json)

| Rows | Momentum scheme | Frequency error | Modal decay (s⁻¹) | Final energy / initial energy |
|---:|---|---:|---:|---:|
| 30 | none | -20.69% | 0.02981 | 0.8516 |
| 30 | limited2 | -20.22% | 0.07332 | 0.5623 |
| 30 | plic_mass | -20.41% | 0.06401 | 0.5860 |
| 30 | plic_fct | -20.78% | 0.02366 | 0.8486 |
| 120 | none | -5.46% | 0.26280 | 0.3030 |
| 120 | limited2 | -5.54% | 0.08609 | 0.4957 |
| 120 | plic_mass | -5.61% | 0.06807 | 0.5460 |
| 120 | plic_fct | -6.15% | 0.01353 | 0.8893 |
| 240 | none | -3.77% | 0.37049 | 0.2758 |
| 240 | limited2 | -3.28% | 0.09072 | 0.4750 |
| 240 | plic_mass | -3.47% | 0.05987 | 0.5852 |
| 240 | plic_fct | -3.88% | 0.01078 | 0.9008 |

## Flux-corrected dual momentum

The optional `plic_fct` scheme applies flux-corrected transport to the staggered MAC momenta on both directional sweeps. A Lax–Wendroff correction to the donor flux is limited by the available velocity range and the receiving dual masses. Each internal face contributes equal and opposite momentum to its adjacent dual cells. The moving phase still supplies the mass flux. Wall fluxes retain the donor treatment.

A compact cosine-to-the-fourth velocity pulse translates 0.1 domain lengths at Courant number 0.4 in each direction. The positive-speed L1 errors on 40, 80 and 160 cells are 0.007770, 0.002457 and 0.000685 for the corrected flux, compared with 0.025961, 0.013953 and 0.007317 for the donor. Both Hysing cases pass the 0.1 s SI-to-bubble-unit comparison on 8 and 16 cells per diameter. [Translation, unit conversions and terminal contour measurements](artifacts/leg_hysing/flux_corrected_momentum.json)

At 20 × 240 in the inviscid sealed tank, flux correction raises retained energy from 58.52% to 90.08% and reduces measured modal decay from 0.05987 to 0.01078 s⁻¹. The frequency error changes from −3.47% to −3.88%. With physical viscosities, compare the fitted rates to the weak-damping value of 0.007896 s⁻¹. [Physical-viscosity runs](artifacts/capillary_viscous_momentum.json)

| Mesh | Amplitude (mm) | Momentum | Stress | Frequency error | Decay at 20 samples/period (s⁻¹) | Decay at every step (s⁻¹) |
|---|---:|---|---|---:|---:|---:|
| 20 × 30 | 5.0 | plic_fct | component | -20.76% | 0.02509 | — |
| 20 × 30 | 5.0 | plic_mass | component | -20.40% | 0.06527 | — |
| 20 × 120 | 5.0 | plic_fct | component | -6.14% | 0.01484 | — |
| 20 × 120 | 5.0 | plic_fct | conservative | -6.11% | 0.01730 | — |
| 20 × 120 | 5.0 | plic_fct | harmonic | -6.12% | 0.01703 | — |
| 20 × 120 | 5.0 | plic_mass | component | -5.60% | 0.06931 | — |
| 20 × 240 | 0.5 | plic_fct | component | -1.31% | 0.00738 | 0.00562 |
| 20 × 240 | 5.0 | plic_fct | component | -3.87% | 0.01176 | 0.01213 |
| 20 × 240 | 5.0 | plic_fct | conservative | -3.83% | 0.01605 | — |
| 20 × 240 | 5.0 | plic_fct | harmonic | -3.83% | 0.01577 | — |
| 20 × 240 | 5.0 | plic_mass | component | -3.46% | 0.06103 | — |
| 40 × 240 | 0.5 | plic_fct | component | -0.86% | 0.00824 | 0.00551 |
| 40 × 240 | 5.0 | plic_fct | component | -3.47% | 0.00878 | 0.00826 |

The optional stepwise envelope uses the same complete lobes, initial release and logarithmic fit as the 20-sample estimator. Only the times eligible for a lobe maximum change. At 20 × 240 and 0.5 mm amplitude this changes the fitted rate from 0.00738 to 0.00562 s⁻¹. The legacy value alone falls inside the 10% damping tolerance. At the original 5 mm amplitude on 40 × 240, the 20-sample value is 0.00878 s⁻¹, 11.2% above theory. The same run measured at every solver step gives 0.00826 s⁻¹, 4.6% above theory. Both estimates use the release and five complete-lobe peaks. The 10% criterion depends on the observation method at this resolution and duration.

A separate equal-density viscous test compares the full amplitude history against the published Prosperetti samples used by Basilisk and Gerris. [Independent capillary-wave history](PROSPERETTI-CAPILLARY-WAVE.md)

## Duration and time-step checks

These physical-viscosity waves use 40 columns, sealed lids, component diffusion and the bounded momentum transport. Relative frequency is compared to the original single-liquid dispersion; each damping error uses the original weak-viscosity value 0.007896 s⁻¹. Halving the Courant limit from 0.2 to 0.1 leaves the time steps identical because the capillary stability limit is tighter. The six-period history samples a longer decay envelope. [Complete time histories and extracted peaks](artifacts/capillary_wave_duration.json)

| Rows | Amplitude (mm) | Periods | Courant limit | Steps | Frequency error | Decay at 20 samples/period, s⁻¹ (error) | Decay at every step, s⁻¹ (error) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 240 | 5 | 3 | 0.2 | 1561 | -3.47% | 0.00878 (+11.2%) | 0.00826 (+4.6%) |
| 240 | 5 | 3 | 0.1 | 1561 | -3.47% | 0.00878 (+11.2%) | 0.00826 (+4.6%) |
| 240 | 5 | 3 | 0.04 | 3055 | -3.47% | 0.00840 (+6.4%) | 0.00786 (-0.4%) |
| 240 | 5 | 6 | 0.2 | 3120 | -3.39% | 0.00849 (+7.5%) | 0.00836 (+5.9%) |
| 240 | 5 | 9 | 0.2 | 4680 | -3.32% | 0.00847 (+7.2%) | 0.00830 (+5.1%) |
| 480 | 5 | 3 | 0.2 | 2041 | -2.90% | 0.00650 (-17.7%) | — |
| 480 | 0.5 | 3 | 0.2 | 2041 | -0.45% | 0.00639 (-19.1%) | — |

## Two-layer dispersion

A sealed two-fluid tank admits an independent inviscid normal-mode solution. Applying zero normal velocity at both lids gives potential-flow inertias ρₗ coth(khₗ) and ρᵤ coth(khᵤ). The linearized pressure jump gives squared angular frequency [(ρₗ−ρᵤ)gk + σk³] divided by the sum of those inertias. This benchmark uses a 0.04 m lower layer and 0.06 m upper layer, 0.1 m wavelength, 0.5 mm amplitude and zero gravity and viscosity. The lower density is 1,000 kg/m³. Only the upper density varies at each resolution. The historical single-liquid reference is 4.25634 rad/s for all three cases. [Measured zero crossings and two-layer frequencies](artifacts/rigid_lid_dispersion.json)

| Cells per axis | Density ratio | Two-layer reference (rad/s) | Measured (rad/s) | Relative error |
|---:|---:|---:|---:|---:|
| 20 | 2 | 3.48225 | 3.41520 | -1.93% |
| 20 | 10 | 4.06047 | 3.98711 | -1.81% |
| 20 | 1000 | 4.25424 | 4.19123 | -1.48% |
| 40 | 2 | 3.48225 | 3.44685 | -1.02% |
| 40 | 10 | 4.06047 | 4.02755 | -0.81% |
| 40 | 1000 | 4.25424 | 4.23476 | -0.46% |

## Hysing Case 2 terminal shape

The comparison uses the original sampled disc, Youngs PLIC geometry, conservative viscous stress, harmonic vertex viscosity and identical surface tension. The new flux is active from release. Each pair gives donor followed by corrected geometric Jaccard at 3 s. The skirt is the region below 0.8125 m. [Baseline contours](HYSING-GEOMETRIC-OVERLAP.md)

| Cells per initial diameter | Independent contour | Whole overlap | Skirt overlap |
|---:|---|---:|---:|
| 16 | TP2D | 0.81861 / 0.87907 | 0.00000 / 0.11336 |
| 16 | FreeLIFE | 0.78752 / 0.84713 | 0.00262 / 0.09148 |
| 16 | MooNMD | 0.81311 / 0.88565 | 0.05799 / 0.02302 |
| 32 | TP2D | 0.94722 / 0.95668 | 0.00000 / 0.01943 |
| 32 | FreeLIFE | 0.89781 / 0.90877 | 0.01961 / 0.01301 |
| 32 | MooNMD | 0.94274 / 0.94583 | 0.13734 / 0.00812 |

At 16 cells the corrected flux improves whole-bubble overlap with all three groups. Its skirt overlap improves for TP2D and FreeLIFE and decreases for MooNMD. These coarse-grid results leave the terminal breakup gate open.

At 32 cells the corrected flux raises whole-bubble Jaccard against TP2D from 0.94722 to 0.95668. Its skirt Jaccard rises to 0.01943 for TP2D, decreases for the other two groups, and the terminal gas contour remains connected. The coarse-mesh skirt gains do not hold across references on refinement.

## Hysing early trajectory

Digitized TP2D, FreeLIFE and MooNMD observations are compared at their own sample times. Each window includes one reference value from each group within 0.025 s of its centre. The table gives the mean absolute error of the three comparisons, with the donor and corrected momentum schemes on the same grid. [Signed errors and reference values](artifacts/leg_hysing/flux_corrected_trajectory.json) · [Donor baseline](artifacts/leg_hysing/plic_gravity_trajectory.json)

| Cells per diameter | Window centre (s) | Speed MAE, donor / corrected (m/s) | Centroid MAE, donor / corrected (m) |
|---:|---:|---:|---:|
| 16 | 0.50 | 0.00070 / 0.00210 | 0.00128 / 0.00178 |
| 16 | 0.75 | 0.00245 / 0.00224 | 0.00055 / 0.00150 |
| 16 | 1.00 | 0.00111 / 0.00350 | 0.00103 / 0.00133 |
| 32 | 0.50 | 0.00116 / 0.00054 | 0.00124 / 0.00149 |
| 32 | 0.75 | 0.00193 / 0.00169 | 0.00052 / 0.00098 |
| 32 | 1.00 | 0.00129 / 0.00238 | 0.00102 / 0.00118 |
| 64 | 0.50 | 0.00161 / 0.00090 | 0.00112 / 0.00125 |
| 64 | 0.75 | 0.00174 / 0.00166 | 0.00056 / 0.00059 |
| 64 | 1.00 | 0.00156 / 0.00222 | 0.00107 / 0.00099 |

At 32 cells the corrected flux reduces speed MAE in the first two windows but increases it at 1 s. Centroid MAE increases in all three windows. Terminal contour overlap and early trajectory errors therefore remain separate acceptance measures.

## Timing of the Hysing momentum change

Run the original donor transport through 2.5 s and activate the flux correction during the final 0.5 s. Gas inventory in the donor boxes at the instant of the switch agrees with the independent donor run to within 10⁻¹⁰ m². Additional paired trajectories switch at intermediate times or use the correction throughout. Entries give terminal skirt geometric Jaccard against independent contours. [Late-switch budgets and contours](artifacts/leg_hysing/late_flux_corrected_momentum.json) · [Intermediate switches](artifacts/leg_hysing/intermediate_flux_corrected_momentum.json)

| Cells per diameter | Activation time (s) | Gas in donor boxes at 2.5 s (m²) | TP2D | FreeLIFE | MooNMD |
|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 0.0085460 | 0.11336 | 0.09148 | 0.02302 |
| 16 | 1 | 0.0086416 | 0.15090 | 0.16871 | 0.05264 |
| 16 | 1.5 | 0.0079717 | 0.06444 | 0.21643 | 0.07995 |
| 16 | 2 | 0.0090651 | 0.00141 | 0.04207 | 0.14101 |
| 16 | 2.5 | 0.0094078 | 0.00000 | 0.03556 | 0.19433 |
| 32 | 0 | 0.0147161 | 0.01943 | 0.01301 | 0.00812 |
| 32 | 1 | 0.0149449 | 0.00000 | 0.01262 | 0.01195 |
| 32 | 1.5 | 0.0146237 | 0.00000 | 0.00942 | 0.00774 |
| 32 | 2 | 0.0145732 | 0.00000 | 0.02051 | 0.00533 |
| 32 | 2.5 | 0.0141679 | 0.00000 | 0.02314 | 0.14448 |
| 64 | 2.5 | 0.0159500 | 0.00000 | 0.00009 | 0.00017 |

## Reproduce

Install the CPU AMG extra and run from the repository root.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_projection_energy.py
python scripts/verify_rigid_lid_capillary_wave.py
for periods in 6 9; do
  python scripts/verify_capillary_mode_signal.py --nx 40 --ny 240 --periods "$periods" --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport plic_fct --step-envelope
done
for cfl in .1 .04; do
  python scripts/verify_capillary_mode_signal.py --nx 40 --ny 240 --periods 3 --cfl "$cfl" --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport plic_fct --step-envelope
done
for amplitude in .005 .0005; do
  python scripts/verify_capillary_mode_signal.py --nx 40 --ny 480 --periods 3 --amplitude "$amplitude" --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport plic_fct
done
for nx in 20 40; do
  for amplitude in .005 .0005; do
    python scripts/verify_capillary_mode_signal.py --nx "$nx" --ny 240 --amplitude "$amplitude" --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport plic_fct --step-envelope
  done
done
for stress in conservative harmonic; do
  python scripts/verify_capillary_mode_signal.py --ny 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport plic_fct --viscous-stress "$stress"
done
python scripts/verify_dual_momentum_advection.py
python scripts/verify_hysing_subcell_observables.py --cpd 16 32 64 --end 1 --flux-corrected-momentum
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --flux-corrected-momentum
python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 64 --geometric-overlap --pressure-preconditioner amg --flux-corrected-momentum
python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 64 --geometric-overlap --pressure-preconditioner amg --flux-corrected-momentum --momentum-start 2.5
for t in 1 1.5 2; do
  python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 --geometric-overlap --pressure-preconditioner amg --flux-corrected-momentum --momentum-start "$t"
done
for scheme in plic_mass plic_fct; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport "$scheme"
done
for scheme in none limited2 plic_mass plic_fct; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --inviscid --sealed-lid --pressure-preconditioner amg --momentum-transport "$scheme"
done
```
