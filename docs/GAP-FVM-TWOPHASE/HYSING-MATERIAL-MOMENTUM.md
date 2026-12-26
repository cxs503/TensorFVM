# Advecting material velocities with the geometric phase transfers

The high-density moving contact has a sharp momentum jump even when the volume transport and the donor range are resolved. The mixture-velocity scheme spreads this jump. An optional scheme fits two material velocities on each staggered control volume, advects their momenta using the separate gas and liquid volume transfers, and combines them using the updated MAC masses. Select `momentum_advection_scheme="plic_material_fct"` in the sealed two-phase PLIC solver or pass `material_momentum=True` to the Hysing factory. [Mixture transport control and exact moving-contact reference](HYSING-MOVING-CONTACT-MOMENTUM.md)

For local gas mass fraction Y and velocity u, fit the slope s from the eight neighbouring pairs of mass-fraction and velocity differences by least squares. The material velocities u + (1 − Y)s and u − Ys reproduce the original local momentum. Limit the slope so both stay within the observed velocity range for that MAC component. Each phase uses its own dual flux and the bounded donor and transverse FCT correction. When directional PLIC transfers are requested the two donor streams are available separately within each phase. Compute each phase's transport mass from its initial volume and the flux divergence. Assign the resulting velocity to its actual updated phase volume. This last assignment accounts for any volume correction from PLIC or the finite projection residual. A roundoff-scale capacity also permits transfer through dual cells that start or end with an absent phase.

## Independent transport controls

The moving light rectangle carries a prescribed velocity marker in a dense ambient phase. In the constant case its exact momentum equals its light-material area. In the affine case the initial light velocity varies in both coordinates and stays attached to its material point under translation. The independent observation integrates it at the centroid of each exact rectangle/cell intersection before restriction to the MAC placement. The ambient velocity marker is zero. The final relative L1 momentum error is normalized by the exact total marker momentum.

At density ratio 1000 and 31° the x-face placement gives the following results. Across 36 constant-marker cases, the greatest relative L1 error of the material scheme was below 1.5e−11. The affine case measures within-phase transport error that the constant case cannot reveal. [Moving-contact and smooth-profile measurements](artifacts/leg_hysing/material_velocity_transport.json)

| Cells per side | Affine marker, bounded mixture FCT | Affine marker, material FCT | Smooth profile, unsplit FCT | Smooth profile, material FCT |
|---:|---:|---:|---:|---:|
| 24 | 87.50% | 7.54% | 27.73% | 27.73% |
| 48 | 70.32% | 2.97% | 12.32% | 12.32% |
| 96 | 50.02% | 1.14% | 3.60% | 3.60% |

The last two columns use a smooth translated cosine pulse and prescribed density that is stationary along the streamline. Its separately integrated momentum tests a continuously varying velocity field. Across the 36 smooth cases the change in relative L1 ranged from −1.00 to +0.12 percentage points. On the 96-cell x-face grid at −42° and density ratio 1000 the error increased from 4.74% to 4.84%. The transport controls prescribe the advecting velocity. The coupled benchmark additionally updates that velocity by pressure projection, surface tension, gravity and viscosity.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_dual_moving_contact.py
python scripts/verify_dual_moving_contact.py --linear
python scripts/verify_unsplit_dual_transport.py --material
python scripts/verify_hysing_units.py --vof-scheme plic --material-momentum --conservative-stress --harmonic-vertex --implicit-viscosity --duration .1
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --aligned-moment-curvature --match-work --paired-momentum --material-momentum > material.json
python scripts/compare_hysing_momentum_history.py material.json
```

## Hysing Case 2

Start at 2 s, use the matched capillary work and aligned moment curvature on both branches, and advance through 3 s on 58 common steps at 16 cells per diameter. The first integrated gas-field difference of at least one cell area occurs between 2.4154 and 2.4324 s. Full-domain shape L1 improves against FreeLIFE and MooNMD and increases against TP2D. The half-fraction left satellite's vertical displacement changes from +39.82 to +39.72 mm, and its captured area increases from 138.57% to 139.12% of the native TP2D polygon. The contact benchmark and this dynamic comparison support different conclusions about the remaining satellite error. [Paired histories, reference digests and observation brackets](artifacts/leg_hysing/material_momentum_history_16.json)

| Scheme | TP2D L1 (cm²) | FreeLIFE L1 (cm²) | MooNMD L1 (cm²) | TP2D skirt L1 (cm²) |
|---|---:|---:|---:|---:|
| Bounded mixture | 237.07 | 285.05 | 201.67 | 69.56 |
| Material | 239.22 | 283.34 | 201.16 | 69.35 |

At 32 cells per diameter, repeat the paired command above with `--cpd 32`. Both branches take 118 common steps from 2 to 3 s. The first full-field area difference of one cell occurs between 2.2171 and 2.2258 s. Switching from bounded mixture to material momentum changes terminal area L1 from 128.89 to 126.54 cm² against TP2D, 185.93 to 181.77 cm² against FreeLIFE and 121.80 to 124.89 cm² against MooNMD. At half fraction, the left satellite occupies 16.28% and 15.83% of the original TP2D polygon area respectively. Thus both methods overpredict its area at 16 cells and underpredict at 32. The independent moving-contact improvement does not establish converged satellite capture. [32-cell common-step histories and source digests](artifacts/leg_hysing/material_momentum_history_32.json)
