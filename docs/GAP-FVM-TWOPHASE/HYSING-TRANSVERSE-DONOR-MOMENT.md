# Transverse phase moment on limited faces

The experimental unsplit phase update in the Case 2 feedback driver blends a geometrically reconstructed gas-area flux with upwind gas-area flux. The existing limiter scales the geometric transverse first-moment flux by the high-order coefficient. The optional `--donor-tangent` control also transports the upwind donor's transverse centroid on the remaining flux. For signed Courant number C and centred gas moment m in the upwind cell, this term is (1−λ)Cm. Both cells on a face receive the same signed transfer in their balance. The low-order centroid is used only where λ is below one. [Per-grid and per-group evidence](artifacts/leg_hysing/donor_transverse_moment.json)

## Frozen terminal velocity

Initialize gas area and both moments from each original terminal polygon. Trace the polygon under the frozen MAC velocity to obtain an independent one-step reference. The full-step absolute error in the first-moment increment has units of m³. The paired fluxes give the same area update at this step. Endpoint tracing at two polygon subdivisions estimates the reference sensitivity.

| Cells per diameter | Group | Existing error (10⁻⁶ m³) | Donor-centroid error (10⁻⁶ m³) |
|---:|---|---:|---:|
| 8 | TP2D | 74.00 | 71.40 |
| 8 | FreeLIFE | 117.92 | 118.70 |
| 8 | MooNMD | 83.17 | 80.57 |
| 16 | TP2D | 19.272 | 19.236 |
| 16 | FreeLIFE | 29.671 | 29.544 |
| 16 | MooNMD | 24.768 | 24.741 |

## Native satellite translation and reversal

Translate the original left TP2D polygon by 0.0625 m in both axes and back, using Courant number 0.25 per axis. The padded domain has a quarter-cell initial offset. Integer-cell endpoint shifts give an exact permutation of independently integrated polygon fractions and centred moments. Compare the two face-balance controls with full geometric remaps of the gas moments and native PLIC. At 16 cells per parent diameter the satellite's area-equivalent diameter is 1.20 cells.

| Method | Outbound area L1 / satellite area | Return area L1 / satellite area |
|---|---:|---:|
| Limited moment flux | 69.46% | 47.85% |
| With donor centroid | 71.16% | 49.42% |
| Full geometric moment remap | 45.36% | 51.79% |
| Full geometric PLIC remap | 61.99% | 44.04% |

The moment update conserves the total area to roundoff in this test. Its donor-centroid correction does not recover the unresolved satellite shape during translation. The full geometric moment remap has the smallest outbound error on this mesh and the largest error after reversal. The archive also records independent oscillating-drop measurements for comparisons with capillary dynamics.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 8 16 --donor-tangent
python scripts/verify_hysing_satellite_moment_translation.py "$FEATFLOW" --cpd 16 32 64
python scripts/verify_moment_drop_release.py --cpd 8 --box 4 --deformation .04 --full-cycle --mode-energy --models height_facet moment_donor_tangent
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc --donor-tangent
```

On the 32-cell parent grid, the outbound/returned relative area errors are 17.88%/28.72% for the existing limited flux and 17.67%/28.58% with the donor centroid. Geometric moment remapping gives 8.64%/13.31% and geometric PLIC gives 22.89%/25.24%. The largest measured improvement on this grid comes from transporting the reconstructed material across both directions in one remap. Coupling that remap to momentum requires signed transfers on the actual staggered faces.

## Physical faces crossed by the geometric remap

For a uniform displacement of up to one cell in each direction, `translate_periodic_moments(..., flux_ledger=ledger, face_fluxes=True)` reports signed occupied volumes on each staggered face. The occupied phase is gas when the input is gas fraction. For each reconstructed band, integrate paths above its lower cut and subtract those above its upper cut. A trajectory crossing two faces contributes on the correct face of the neighbouring cell after the first crossing. Apply donor mixture weights before transferring those contributions. The resulting face difference reproduces the change in each cell and the repeated seam faces agree with the periodic crossing totals.

Translate an equal-area disk through a square observation box at 45°. Its analytic split between the upper and inward faces is given by the area of a circular segment. At 32 cells per parent diameter with the disk shifted by R/√2 across the diagonal, maximum box inventory error is 0.92% of disk area with the geometric moment remap and 3.13% with geometric PLIC. The signed upper-face errors are respectively +0.596% and +0.236%. At 64 cells the moment remap has 0.301% maximum inventory error and +0.013% upper-face error. The test includes both offsets and three resolutions. [Analytic face splits and inventory measurements](artifacts/leg_hysing/moment_remap_face_fluxes.json)

On the 16-cell parent Hysing mesh the optional donor-centroid limiter gives terminal moment-branch area errors of 232.10, 267.39 and 199.58 cm² against TP2D, FreeLIFE and MooNMD. The corresponding original errors are 248.13, 274.98 and 206.87 cm². The rise-speed RMS outside the published range increases from 5.754 to 5.798 mm/s. These measurements use the coupled variable-velocity phase solver. The physical-face geometric remap benchmark above uses prescribed uniform velocity.

```sh
python scripts/verify_hysing_corner_transport.py --native-directory "$FEATFLOW" --moments --cpd 16 32 64
```

## Variable shear and material momentum

The geometric moment solver can integrate the phase volumes crossing each physical face for a shear displacement that varies linearly within each row or column. Use `shear_periodic_moments(..., flux_ledger=ledger, face_fluxes=True)` for edge displacements up to one cell. The ledger includes the signed gas volume and the positive gas and liquid volumes in units of one cell volume. Opposed streams can exchange material even when their net face volume is zero.

Test four strip orientations, two widths, both shear axes and three velocity profiles. For each original strip, clip its donor polygon against the straight lines corresponding to the final position crossing the left or right face. Accumulate the results independently on the physical faces. Across 48 cases, the maximum absolute errors are 3.20×10⁻¹⁵ cell volumes for positive gas, 1.45×10⁻¹⁵ for negative gas and 3.20×10⁻¹⁵ for positive liquid (rounded upwards). The maximum cellwise residual in the fraction update is 2.23×10⁻¹⁶. [All individual nonuniform shear comparisons](artifacts/leg_hysing/nonuniform_shear_faces.json)

A separate manufactured contact assigns phase velocities of +0.75 and −0.25 m/s. Prescribe advection independently by a sine or opposed shear. Calculate the target staggered velocity from exact sheared polygon areas and the two constant material velocities. `periodic_phase_increment` extends the existing velocity fit and momentum limiter across both periodic seams. On 16- and 32-cell grids at liquid-to-gas density ratio 1000, maximum errors over both components including the seam are 2.23×10⁻¹³ and 1.12×10⁻¹³ m/s. On the same periodic data, applying the interior update with its physical boundary stencil gives peaks of 0.341 and 0.529 m/s near the boundary. This control isolates one prescribed transport step. Hysing rise also requires pressure projection, gravity and surface tension on its sealed domain. [Material contact and seam comparisons](artifacts/leg_hysing/periodic_material_contact.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_moment_shear.py
python scripts/verify_shear_material_contact.py --cells 16 32
```

## Rigid rotation of the original satellite

The installed `rotate_periodic_moments` transports area and centred vector moments through three affine shears per rotation of at most 90°. It accepts physical cell dimensions, an off-axis centre in cell units and either sign of angle. An optional ledger integrates gas and positive liquid transfers along the shear paths. A padded domain permits comparison with free-space rotation.

Rotate the native left TP2D polygon 30° about an external centre, then reverse the motion. Re-clip the analytically rotated polygon at the first endpoint and use the original polygon at the return. Both transport methods use the same mesh and shear steps, each bounded by 0.75 cells. The area errors below are relative to the polygon area.

| Cells per parent diameter | PLIC rotated | Moments rotated | PLIC returned | Moments returned |
|---:|---:|---:|---:|---:|
| 16 | 11.64% | 13.91% | 12.34% | 8.52% |
| 32 | 10.75% | 2.81% | 13.19% | 3.20% |
| 64 | 2.03% | 1.14% | 1.73% | 1.39% |

On the 32-cell parent grid the PLIC centroid displacement error is 0.516 mm after rotation and 0.687 mm after return. Moment transport preserves the centroid within 10⁻⁶ mm in these runs. Its coarse-grid outbound shape error still exceeds the PLIC value. [Centroid errors, mass drift, cell balance and boundary gas](artifacts/leg_hysing/native_satellite_rotation.json)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_satellite_rotation.py "$FEATFLOW" --cpd 16 32 64
```

### Uniform-density residual in moment reconstruction

An optional reconstruction `uniform_residual=True` mixes the supporting cut with the cell's mean fraction where a resolved band is unavailable. Both parts have the measured area. The uniform part has zero centred moment, so the mixing weight is the ratio of measured moment magnitude to the supporting cut's moment magnitude. The default mixture uses a reflected cut. Translation, shear, rotation and interior face transfer accept the option. An analytic regression checks mass leaving a partially occupied cell and the first moments about both its donor and receiver.

For the rotated TP2D satellite this variation increases outbound/return area errors from 2.81%/3.20% to 3.07%/3.49% at 32 cells per parent diameter. At 64 cells the corresponding changes are 1.14%/1.39% to 1.16%/1.40%. At eight parent cells in coupled Hysing Case 2 it lowers the moment branch's terminal TP2D L1 from 701.36 to 695.29 cm², and the rise-speed RMS outside the reference range from 42.761 to 42.347 mm/s. These contrasting results support retaining the reconstruction as a controlled option. [Rotation at three resolutions](artifacts/leg_hysing/uniform_residual_rotation.json)

### Boundary transfers of satellite gas

With `--window-fluxes` the paired phase driver records gas storage and the inward-positive integrated transfers through each of the four boundaries of each fixed terminal-reference window at every accepted step. For the eight-cell left window expanded by two radii, baseline PLIC starts with 66.19 cm² and finishes with 37.92 cm². The net loss through its upper boundary is 28.26 cm². With transported moments, the corresponding upper-boundary loss is 4.82 cm² and the terminal storage is 62.19 cm². The maximum one-step balance residuals in this window are below 6×10⁻¹¹ cm². A window fixed at the terminal location measures local transport during breakup and can contain other gas earlier in the trajectory. [Both sides, all margins, original digests and terminal errors](artifacts/leg_hysing/satellite_window_fluxes_8.json)

```sh
python scripts/verify_hysing_satellite_rotation.py "$FEATFLOW" --uniform-residual --cpd 16 32 64
python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --uniform-residual
```

At 32 cells per diameter with height/facet curvature and the same integrated initial disc, transporting the donor centroid reduces terminal L1 against TP2D from 169.27 to 150.37 cm², FreeLIFE from 224.04 to 220.62 cm², and MooNMD from 141.80 to 116.72 cm². Rise-speed RMS outside the reference envelope falls from 0.958 to 0.599 mm/s, although time spent inside also falls from 73.0% to 66.3%. Both runs take 121 accepted steps from 2 to 3 s. Use the paired-phase command above with `--cpd 32` and repeat without `--donor-tangent` for its control. [Matched inputs and endpoint errors](artifacts/leg_hysing/donor_transverse_moment_32.json)

## Transverse velocity gradients in phase transport

The optional affine velocity model reconstructs the normal speed at both ends of each MAC face. It averages opposing face slopes to obtain the cell's two transverse derivatives and integrates the coupled first-moment velocity source by the trapezoidal rule. The average is exact for spatially affine velocities. The low-order bound uses the mean face velocity. The two phase branches share an adaptive time step within each run, so enabling endpoint-based CFL control can change the time grid between runs.

The analytic test transports the original left TP2D satellite in a prescribed trace-free linear velocity field. A matrix exponential maps the original vertices to an independent end contour. Polygon intersections give the target cell fractions and first moments. At 32 cells per initial bubble diameter the shear area error falls from 0.650% to 0.247% of the satellite area and the centroid error from 12.60 μm to roundoff. For rotation the area error falls from 1.824% to 1.524% at 32 cells but rises from 2.863% to 3.242% at 16. All gradients, time steps, signed centroid offsets and input hashes are in [the analytic record](artifacts/leg_hysing/affine_phase_moment_source.json).

The coupled runs start from the common 2 s warm state with an exactly integrated initial disc and use material momentum and height/parabola curvature. The three area columns are terminal gas-area L1 errors in cm². The final column is the time RMS distance outside the three-code rise-speed envelope in mm/s.

| Cells per diameter | Moment transport | TP2D | FreeLIFE | MooNMD | Speed |
|---:|---|---:|---:|---:|---:|
| 8 | Normal-linear | 701.36 | 623.11 | 653.73 | 42.76 |
| 8 | Face profile only | 711.54 | 617.63 | 666.17 | 46.03 |
| 8 | Transverse source only | 763.96 | 686.72 | 705.43 | 49.31 |
| 8 | Affine | 752.99 | 681.07 | 694.92 | 51.43 |
| 16 | Normal-linear | 220.76 | 269.48 | 168.80 | 6.59 |
| 16 | Face profile only | 225.14 | 261.59 | 180.16 | 6.98 |
| 16 | Transverse source only | 248.24 | 266.20 | 180.78 | 6.85 |
| 16 | Affine | 242.49 | 270.70 | 181.74 | 7.03 |
| 32 | Normal-linear | 129.58 | 206.42 | 101.64 | 0.83 |
| 32 | Uniform residual | 130.29 | 206.07 | 103.45 | 0.76 |
| 32 | Face profile only | 140.06 | 223.42 | 104.10 | 0.88 |
| 32 | Transverse source only | 131.56 | 207.83 | 98.49 | 0.25 |
| 32 | Affine | 127.16 | 204.17 | 99.40 | 0.67 |

The 8- and 16-cell coupled grids give larger errors with affine transport. At 32 cells the affine model reduces all three full-field errors and the speed RMS, yet the left satellite window (two-radius margin) retains only 7.33 cm² against 8.57 cm² for normal-linear transport and 11.05 cm² in TP2D. The two runs start this window at 19.09 cm² and lose 11.07 and 10.03 cm² respectively through its upper boundary over 2 to 3 s. The option remains experimental. The [coupled record](artifacts/leg_hysing/coupled_affine_window_comparison.json) also contains the uniform-residual control, PLIC controls and all signed window transfers.

```sh
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_affine_moment_source.py "$FEATFLOW" --cpd 16 32 64
for n in 8 16 32; do
    for variant in '' --affine-phase-velocity --uniform-residual; do
        python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd "$n" --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes $variant
    done
done
```

The component experiment applies the face profile and the transverse velocity source separately. For 32-cell shear, the face profile alone gives 0.247% area error but leaves the centroid error at 12.60 μm. The source alone reproduces the centroid to roundoff and leaves the area error at 0.650%. For 32-cell rotation, the source alone reduces centroid error from 11.97 to 0.133 μm. These one-step measurements use the same time step and exact initial moments for every model. The coupled driver accepts `--affine-component faces` or `--affine-component source` and uses the same endpoint CFL rule in both cases.
