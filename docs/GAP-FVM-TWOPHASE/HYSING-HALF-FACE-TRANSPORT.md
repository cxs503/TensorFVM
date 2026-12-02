# PLIC transport with two speeds per face

On a coarse MAC face, opposing normal velocities can have zero mean while one half transports liquid and the other transports gas. TensorFVM now accepts two signed normal speeds per face with `advect_plic(..., half_face_velocities=True)`. Each half chooses its own upwind cell. Integrating that cell's PLIC plane over the half-width swept rectangle gives a signed liquid flux. Their sum is the liquid flux used in the finite-volume update. Gas flux is the mean mixture flux minus liquid flux. Each half must satisfy the directional CFL bound.

For a single MAC grid, `TwoPhaseConfig.plic_half_face_velocities=True` reconstructs the half-face speeds from the tangential variation of the coarse face means, with a monotonized central slope and one-sided secants at the tangential ends. The two values average to the original face speed. The stable step includes their maximum magnitude. The mass-consistent momentum update receives the same phase flux ledger as the fraction update.

The analytical counterflow regression has a planar interface bisecting the face with gas moving at +1 and liquid at −1. At directional Courant number 0.25 the gas flux is 0.125 cell areas and the mixture flux is zero. Tests exercise both axes, the individual-half CFL check, equal-speed recovery of ordinary Youngs and ELVIRA transport, affine shear reconstruction and sealed-wall fluxes.

## Restricted Hysing Case 2 flow

Use the same sampled and integrated initial disks, fine coupled velocities and 2.4–2.5 s clock as the [transport refinement controls](HYSING-TRANSPORT-REFINEMENT.md). Retain the two original fine normal velocities per coarse face, or estimate those velocities from coarse MAC data. All three coarse phase fields begin with the same block averages for each initializer and see the same integrated mixture flux. Excess is coarse minus fine skirt gas at 2.5 s, in m².

| Source of velocity | Sampled excess | Integrated excess | Sampled skirt geometric Jaccard | Integrated skirt geometric Jaccard |
|---|---:|---:|---:|---:|
| Face mean | 0.00020914 | 0.00020993 | < 3e-11 | < 3e-11 |
| Coarse linear estimate | 0.00015059 | 0.00015108 | < 3e-11 | < 3e-11 |
| Fine velocity pair | 0.00000401 | 0.00000396 | 0.000725 | 0.000826 |

The fine pair reduces excess skirt area by about 98.1%, and the coarse linear estimate by 28.0% in each run. Comparing spatial position still gives very little intersection at the common coarse observation scale. With the sampled disk the fine-pair single-step contribution is −0.00006177 m² and the accumulated phase-state contribution is +0.00006579 m². Their cancellation explains the small endpoint area difference. Accurate total area alone does not recover the fine geometry. [Fine velocity pairs](artifacts/leg_hysing/restricted_skirt_half_faces.json) · [Coarse estimates](artifacts/leg_hysing/restricted_skirt_linear_half_faces.json)

## Prescribed shear of the independent digitized contours

Apply the affine velocity v = 1.5(x−0.5) m/s for one second, reverse for one second, then compare the returned phase to exact cell integrals of each original polygon. The half-face centroids give the exact mean velocity on each individual half for this affine field. Both variants use the same number of steps. Each entry is the returned skirt L1 error divided by the exact skirt area at 32 cells per initial diameter, in percent.

| Reference | Youngs mean / half | ELVIRA mean / half |
|---|---:|---:|
| TP2D | 33.33 / 32.94 | 37.49 / 34.45 |
| FreeLIFE | 52.74 / 52.49 | 46.13 / 46.30 |
| MooNMD | 86.35 / 86.60 | 76.79 / 76.73 |

The response depends on contour geometry and reconstruction. Paired SI and bubble-unit coupled solves through 0.1 s pass on both 8- and 16-cell grids in Cases 1 and 2. Maximum relative gas-volume drift across those four pairs is 5.33e-15. [Shear controls on three meshes](artifacts/leg_hysing/prescribed_fragment_half_face_shear.json) · [Mean-speed controls](artifacts/leg_hysing/prescribed_fragment_transport.json) · [Unit conversion errors](artifacts/leg_hysing/linear_half_face_units.json)

## Coupled Case 2 terminal comparison

Apply the linear velocity estimate from initialization through 3 s. Pair every measured mesh with the same Youngs reconstruction, AMG pressure preconditioner, sampled disk, harmonic vertex viscosity and mass-consistent momentum transport. The skirt columns use geometric intersections with each independent contour.

| Cells per diameter | Face velocity | Height (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | mean | 1.147396 | 0.221566 | 4 | < 1e-12 | 0.00262 | 0.05799 |
| 16 | linear | 1.147327 | 0.220119 | 2 | 0.00013 | 0.01381 | 0.10109 |
| 32 | mean | 1.145425 | 0.220287 | 2 | < 1e-12 | 0.01961 | 0.13734 |
| 32 | linear | 1.145863 | 0.220924 | 0 | < 1e-12 | 0.02784 | 0.02711 |
| 64 | mean | 1.142108 | 0.219137 | 0 | < 1e-12 | < 1e-12 | 0.00019 |
| 64 | linear | 1.142101 | 0.218905 | 0 | < 1e-12 | 0.00001 | 0.00004 |

At 16 cells the linear estimate changes the number of detached contours from four to two and improves skirt overlap with FreeLIFE and MooNMD. TP2D skirt overlap remains below 0.001. At 32 cells linear half-face transport loses both detached contours and gives opposite changes in overlap against FreeLIFE and MooNMD. At 64 cells both treatments give one main contour and all skirt scores are below 0.0002. [Coupled results and budgets](artifacts/leg_hysing/coupled_linear_half_faces.json)

## Reproduce

Set LETHE to a checkout containing revision `156cc051038a296fb16897f1a942c54d6b3b44ba`.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_restricted_transport.py --split-error --half-face-velocities
python scripts/verify_hysing_restricted_transport.py --split-error --linear-velocity
# Repeat each restricted comparison with --exact-disc for the integrated initial disk.
python scripts/verify_hysing_fragment_shear.py "$LETHE" --cpd 16 32 64 --half-face-velocities
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --half-face-velocities
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --geometric-overlap --half-face-velocities
```

The [directional momentum comparison](HYSING-COUNTERFLOW-MOMENTUM.md) tests how opposing phase transfers on these faces carry tangential momentum.
