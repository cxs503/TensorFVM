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

## Evolving replay with a bicubic stream function

Hysing Case 2 starts from rest and uses exact disk/cell intersections. Evolve a single fine state through the first accepted step at or after 2.4 s (2.400317321 s at 16 cells/diameter and 2.400115269 s at 32), then copy it for each replay through 2.5 s. Restrict the fine phase by cell-area averages and the fine normal speed by face-length averages. The coarse phase uses split PLIC, conservative bounds and directional compression. At each step the coarse velocity is the face mean, a limited half-face estimate, the two integrated half-face speeds of a bicubic stream function, or the actual pair of fine face speeds. For the spline, remove the coarse divergence residual using the sealed-box Neumann projection before interpolation. The full fine solutions and their accepted time steps match across all four replays.

The skirt is the region below y = 13/16 m. Excess is coarse skirt gas area minus the restricted fine gas area. Jaccard is the PLIC intersection area divided by the union area, using the common coarse grid. Restarting the coarse phase from the restricted fine field every step gives the local transfer error. Subtracting that transfer from the continuously evolved coarse result gives the effect of accumulated phase-state differences.

| Fine → coarse cells/diameter | Speed profile | Steps | Skirt excess (cm²) | Skirt Jaccard | Local transfer error (cm²) | Accumulated state error (cm²) |
|---|---|---:|---:|---:|---:|---:|
| 16 → 8 | mean | 101 | +0.35376 | 0.623240 | -0.71060 | +1.06436 |
| 16 → 8 | limited | 101 | -0.13346 | 0.678891 | -0.77667 | +0.64321 |
| 16 → 8 | bicubic | 101 | +1.51948 | 0.705431 | +0.35811 | +1.16136 |
| 16 → 8 | fine_pair | 101 | -1.55397 | 0.699483 | -1.98509 | +0.43113 |
| 32 → 16 | mean | 400 | -3.81220 | 0.205774 | -5.69412 | +1.88191 |
| 32 → 16 | limited | 400 | -3.81220 | 0.194531 | -5.81528 | +2.00307 |
| 32 → 16 | bicubic | 400 | -3.81220 | 0.193839 | -5.94292 | +2.13072 |
| 32 → 16 | fine_pair | 400 | -3.81220 | 0.191919 | -6.18504 | +2.37284 |

The maximum discrepancy between the two transfer contributions and the measured terminal excess is 2.502e-16 m². At 16 → 8 the bicubic profile improves geometric overlap over the limited profile while increasing the absolute skirt area discrepancy. The restricted fine calculation supplies a matched numerical reference. Published physical comparisons are recorded in the [four-grid Hysing benchmark](HYSING-FULL-BREAKUP-GRIDS.md).

```sh
python -m pip install -e '.[amg]' pytest
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 16 32; do
  python scripts/verify_hysing_restricted_transport.py --cpd "$n" --exact-disc --split-error --compare-profiles
done
python -m pytest -q tests/test_hysing_restricted_transport.py tests/test_mac_stream_function.py tests/test_vof_plic_interface.py
```

[Eight matched replays, local and accumulated contributions and gas inventories](artifacts/leg_hysing/restricted_skirt_spline_evolving.json)

## Continuous and piecewise-constant speeds on the same face

Use the same accepted fine-grid trajectory, projected coarse MAC speeds and bicubic stream function as the preceding replay. At each time step integrate the continuous face-normal quadratic against each donor's PLIC plane or integrate its two half-face means. The continuous-face calculation has an independent [analytic flux control](HYSING-REVERSING-VORTEX.md#integrating-a-continuous-quadratic-face-profile). The evolving Hysing reference is the area restriction of the fine-grid result. At each resolution the controls have identical fine gas inventories, accepted steps, fine transfers and projection corrections. The skirt cut lies at y = 0.8125 m and the window ends at 2.5 s. The overlap in this comparison uses both PLIC reconstructions on the coarse grid.

| Fine cells/diameter | Normal speed | Steps | Excess (cm²) | Skirt Jaccard | Local transfer (cm²) | Accumulated state (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Half-face means | 101 | +1.51948 | 0.705431 | +0.35811 | +1.16136 |
| 16 | Continuous | 101 | +2.78093 | 0.691595 | +1.79049 | +0.99044 |
| 32 | Half-face means | 400 | -3.81220 | 0.193839 | -5.94292 | +2.13072 |
| 32 | Continuous | 400 | -3.81220 | 0.191025 | -6.73423 | +2.92203 |

At the lower resolution the continuous profile increases the terminal area discrepancy and reduces the skirt overlap. Local flux accuracy alone does not establish improved transport of the evolving interface.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 16 32; do
  python scripts/verify_hysing_restricted_transport.py --cpd "$n" --exact-disc --split-error --quadratic-velocity
done
```

[Paired runs and the complete skirt budgets](artifacts/leg_hysing/restricted_skirt_quadratic_evolving.json)

The [native-grid overlap measurement](HYSING-NATIVE-GRID-OVERLAP.md) repeats the half-face comparison using the fine interface on its own grid and measures shape loss at fixed phase volumes.

### 64-cell replay with the native fine interface

Both coarse phases start from the same fine gas restriction at 2.400027602 s and use 1596 accepted steps to reach 2.5 s. At that time the reference gas area below 0.8125 m is 0.88677 cm². The replayed fine fractions, velocities and pressure agree exactly with the independently saved 2.5 s fine state. Changing from two half-face means to continuous integration reduces the skirt excess from +1.16395 to +0.96279 cm². The native skirt Jaccard is only 1.73e-11 and 1.90e-11 respectively. Thus the smaller area discrepancy still accompanies almost disjoint skirt geometries. Whole-field Jaccard is 0.996502 and 0.996489.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for profile in --spline-velocity --quadratic-velocity; do
  python scripts/verify_hysing_restricted_transport.py --cpd 64 --exact-disc --split-error --native-overlap "$profile"
done
```

[Matched native geometry, local transfer budgets and fine-state check](artifacts/leg_hysing/native_skirt_flux64.json)

## Four matched velocity profiles on the 64-to-32 replay

Begin at the same fine state at 2.400027602 s. Replay the next 1,596 accepted steps to 2.5 s. Match the entire restricted fine terminal observation and each fine flux contribution to the archived mean, limited and fine-pair controls. The reference gas area below 13/16 m is 0.88677 cm². Recompute the local discrepancy from the reset-minus-fine transfer and the accumulated discrepancy from the evolving-minus-reset transfer. Their sum is checked against the directly measured terminal excess.

| Profile | Skirt excess (cm²) | Local (cm²) | Accumulated (cm²) | Geometric Jaccard |
|---|---:|---:|---:|---:|
| mean | +2.09932 | +1.22768 | +0.87164 | 2.4582e-11 |
| limited | +1.51078 | +0.66899 | +0.84179 | 2.908e-11 |
| fine_pair | +0.03957 | -0.62194 | +0.66151 | 0.00082607 |
| bicubic | +1.16395 | +0.28897 | +0.87498 | 3.2457e-11 |

The bicubic speed reduces the net excess relative to a limited linear profile, but their reconstructed gas regions have essentially no overlap with the skirt of the restricted fine result. Even the actual fine-face speed pair leaves a Jaccard index below 0.001. These are matched numerical transport comparisons with an evolving fine reference, and the coarse interface state still limits the result.

[Fine and coarse bicubic inventories and transfers](artifacts/leg_hysing/restricted_bicubic64.json) · [Four matched comparisons](artifacts/leg_hysing/restricted_spline64_comparison.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_restricted_transport.py --cpd 64 --exact-disc --split-error --spline-velocity > /tmp/bicubic64.json
python scripts/check_hysing_restricted_spline64.py /tmp/bicubic64.json --check-archive
```
