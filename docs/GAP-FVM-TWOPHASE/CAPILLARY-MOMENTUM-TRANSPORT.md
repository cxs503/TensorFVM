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
| 120 | none | -5.46% | 0.26280 | 0.3030 |
| 120 | limited2 | -5.54% | 0.08609 | 0.4957 |
| 120 | plic_mass | -5.61% | 0.06807 | 0.5460 |

## Reproduce

Install the CPU AMG extra and run from the repository root.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_projection_energy.py
for scheme in none limited2 plic_mass; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --inviscid --sealed-lid --pressure-preconditioner amg --momentum-transport "$scheme"
done
```
