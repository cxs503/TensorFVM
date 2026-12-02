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

| Mesh | Momentum flux | Frequency error | Decay (s⁻¹) | Decay error |
|---|---|---:|---:|---:|
| 20 × 120 | plic_fct | -6.14% | 0.01484 | +88.0% |
| 20 × 240 | plic_fct | -3.87% | 0.01176 | +49.0% |
| 20 × 30 | plic_fct | -20.76% | 0.02509 | +217.8% |
| 20 × 120 | plic_mass | -5.60% | 0.06931 | +777.8% |
| 20 × 240 | plic_mass | -3.46% | 0.06103 | +673.0% |


## Hysing Case 2 terminal shape

The comparison uses the original sampled disc, Youngs PLIC geometry, conservative viscous stress, harmonic vertex viscosity and identical surface tension. The new flux is active from release. Each pair gives donor followed by corrected geometric Jaccard at 3 s. The skirt is the region below 0.8125 m. [Baseline contours](HYSING-GEOMETRIC-OVERLAP.md)

| Cells per initial diameter | Independent contour | Whole overlap | Skirt overlap |
|---:|---|---:|---:|
| 16 | TP2D | 0.81861 / 0.87907 | 0.00000 / 0.11336 |
| 16 | FreeLIFE | 0.78752 / 0.84713 | 0.00262 / 0.09148 |
| 16 | MooNMD | 0.81311 / 0.88565 | 0.05799 / 0.02302 |

At 16 cells the corrected flux improves whole-bubble overlap with all three groups. Its skirt overlap improves for TP2D and FreeLIFE and decreases for MooNMD. These coarse-grid results leave the terminal breakup gate open.

## Reproduce

Install the CPU AMG extra and run from the repository root.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_projection_energy.py
python scripts/verify_dual_momentum_advection.py
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --flux-corrected-momentum
python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 64 --geometric-overlap --pressure-preconditioner amg --flux-corrected-momentum
for scheme in plic_mass plic_fct; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --sealed-lid --pressure-preconditioner amg --momentum-transport "$scheme"
done
for scheme in none limited2 plic_mass plic_fct; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --inviscid --sealed-lid --pressure-preconditioner amg --momentum-transport "$scheme"
done
```
