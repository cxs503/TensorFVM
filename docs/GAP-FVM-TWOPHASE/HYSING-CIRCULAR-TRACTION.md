# Curved-interface traction and independent stress reconstruction

A circular interface of radius R = 0.25 m separates liquids of viscosity 0.1 and 10 Pa·s. The annular solution has azimuthal velocity (r − R²/r)/(2μ), with an optional rigid rotation Ωr. The velocity is continuous at R. Its radial–tangential shear stress equals R²/r² Pa on both sides. The normal traction and the viscous force divergence vanish in the annulus. A bounded extension inside R/2 avoids the singular axis. The control checks only the shell within 1.5 cell widths of R, away from this extension and the walls. MAC velocities are sampled from the analytic field. Fractions come from circle–cell intersections.

The optional `stress_reconstruction` field on `TwoPhaseConfig` selects Youngs or ELVIRA normals for geometric normal and vertex viscosity. Omitting it uses the phase-transport reconstruction. This permits changing the stresses while retaining the same PLIC flux estimator. The benchmark uses geometric centreline normal viscosity and planar shear viscosity together. The harmonic control uses cell viscosity for normal stresses and harmonic vertex viscosity for shear. The following RMS errors use a centre offset of (+0.25, −0.125) cells. Stress and cell width times force-density error are in Pa.

| Diameter in cells | Stress model | Normal xx error | Shear xy error | Vertical force-density error × h |
|---:|---|---:|---:|---:|
| 32 | Harmonic | 0.18352 | 0.27774 | 0.45337 |
| 32 | Geometric, Youngs | 0.02165 | 0.01016 | 0.03528 |
| 32 | Geometric, ELVIRA | 0.02812 | 0.01873 | 0.04747 |
| 64 | Harmonic | 0.18371 | 0.29368 | 0.46916 |
| 64 | Geometric, Youngs | 0.04394 | 0.01420 | 0.05101 |
| 64 | Geometric, ELVIRA | 0.02329 | 0.01408 | 0.03801 |
| 128 | Harmonic | 0.19158 | 0.29938 | 0.46183 |
| 128 | Geometric, Youngs | 0.04418 | 0.01102 | 0.07370 |
| 128 | Geometric, ELVIRA | 0.01145 | 0.00648 | 0.01536 |

With uniform material the normal stress RMS error drops from 0.0007185 to 0.0001738 to 0.0000433 Pa on these grids. Rigid rotation adds no strain and leaves measured errors unchanged within 10⁻¹² Pa in the regression control. The variable-viscosity table shows sensitivity to both reconstruction and refinement. The force column is scaled by h; a decrease in this column alone does not establish convergence of unscaled force density. [Both offsets, maximum and RMS errors](artifacts/leg_hysing/circular_traction.json) · [Independent planar shear test](HYSING-OBLIQUE-STRESS.md)

## Coupled bubble with the same Youngs phase transport

| Grid | Stress model | TP2D height error at 0.493 s (m) | TP2D speed error at 0.498 s (m/s) |
|---:|---|---:|---:|
| 16 | Harmonic | +0.000903 | −0.001206 |
| 16 | Geometric, Youngs | +0.000033 | −0.004650 |
| 16 | Geometric, ELVIRA | +0.000034 | −0.004641 |
| 32 | Harmonic | +0.000864 | −0.001861 |
| 32 | Geometric, Youngs | +0.000410 | −0.003653 |
| 32 | Geometric, ELVIRA | +0.000409 | −0.003659 |

At 32 cells the two geometric stress estimators differ by 0.0000058 m/s at the speed sample. Enabling geometric viscosity has a much larger effect and worsens the speed discrepancy even while reducing the height discrepancy. The harmonic setting remains the benchmark baseline. The Youngs transport / ELVIRA stress configuration passes four SI and bubble-unit comparisons through 0.1 s on the 8- and 16-cell meshes. [Youngs stress trajectory](artifacts/leg_hysing/independent_stress_youngs.json) · [ELVIRA stress trajectory](artifacts/leg_hysing/independent_stress_elvira.json) · [Paired units](artifacts/leg_hysing/independent_stress_units.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_circular_traction.py
python scripts/verify_hysing_subcell_observables.py --geometric-stress youngs
python scripts/verify_hysing_subcell_observables.py --geometric-stress elvira
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --plic-normal --planar-shear --stress-reconstruction elvira --pressure-preconditioner amg
```
