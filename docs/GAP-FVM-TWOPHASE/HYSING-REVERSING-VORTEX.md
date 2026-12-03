# Return of a disk under Hysing phase transport

The Hysing transported-moment and Youngs-reconstructed-moment updates are
applied to a prescribed single vortex on a 1 m square. A directionally
split Youngs PLIC transport with alternating sweep order, bounded fluxes
and split compression provides a third comparison. Gravity, pressure,
surface tension and momentum feedback are absent from this transport test.

The initial disk has centre (0.5, 0.75) m and radius 0.15 m. The
cell fractions and centred first moments are initialized by integrating the
circle in each cell. The speed scale is 1 m/s. In normalized coordinates,

    u = −sin²(πx) sin(2πy) cos(πt/T)
    v =  sin(2πx) sin²(πy) cos(πt/T)

T = 8 s. The time integral of the modulation vanishes at T, and particles
retraverse the same streamlines. The exact terminal fractions thus equal
the original circle fractions cell by cell. Face velocities use differences
of a common vertex stream function and the exact mean time modulation over
each step. The 16² and 32² meshes take 512 and 1024 steps respectively.

The shape error is the integral of the absolute difference between final
and initial cell fractions. Dividing it by the initial disk area gives the
relative return error. Equal amounts of misplaced gas contribute on both
sides, allowing relative shape errors above 100%. The drift column uses
the absolute value of the domain integral before taking the time maximum.
Intermediate distances to the initial disk are recorded as deformation
observations. The independent return-shape reference applies at 8 s.

| Cells per side | Gas transport | Return error (m²) | Return error / disk area | Peak area drift (m²) |
|---:|---|---:|---:|---:|
| 16 | Carried moments | 0.1154838 | 163.376% | 1.648e-17 |
| 16 | Reconstructed moments | 0.1074663 | 152.034% | 5.551e-17 |
| 16 | Directionally split PLIC | 0.1032395 | 146.054% | 2.288e-15 |
| 32 | Carried moments | 0.0639451 | 90.464% | 1.431e-17 |
| 32 | Reconstructed moments | 0.0621424 | 87.914% | 8.240e-17 |
| 32 | Directionally split PLIC | 0.0691945 | 97.890% | 3.013e-15 |

All six runs pass the 10⁻¹² m² area-drift check. The substantial return
errors quantify an unresolved shape-transport gap on these two grids.
They are reported separately from conservation and from the coupled
Hysing terminal contours.

From the repository root run

```sh
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 python scripts/verify_hysing_reversing_vortex.py --cells 16 32
PYTHONPATH=.:src:scripts python -m pytest -q tests/test_hysing_reversing_vortex.py
```

[Inputs and all observations](artifacts/leg_hysing/reversing_vortex.json) ·
[Prescribed vortex and face sampling](../../src/tensorfvm/vof_verification/cases.py) ·
[Coupled Hysing measurements](HYSING-CONSERVATIVE-MOMENT-REPAIR.md)


## Shape throughout the reversal

For the intermediate shapes, start 4096 evenly spaced material points on
the analytical circle and integrate the continuous vortex velocity using
DOP853. The steady-streamline integration time is
`τ=(T/π)sin(πt/T)`, which gives the same contour at 2 and 6 s. Straight
lines connect the advected points. Intersect the polygon with each grid
cell to obtain an independent gas fraction. At 8 s use the exact original
disk fractions. The numerical MAC face velocities include spatial
discretization, so these errors measure the combined effect of face
sampling and transport.

The table gives cellwise integral absolute differences divided by the
initial disk area, as percentages. The 4 s column measures the fully
stretched configuration. Comparison of 2 and 6 s measures how well
the transport retraces the same shape.

| Cells per side | Method | 2 s | 4 s | 6 s | 8 s |
|---:|---|---:|---:|---:|---:|
| 16 | Split PLIC | 106.722 | 142.219 | 138.031 | 146.054 |
| 16 | Reconstructed moments | 112.850 | 139.442 | 139.765 | 152.034 |
| 16 | Carried moments | 72.777 | 108.399 | 140.538 | 163.376 |
| 32 | Split PLIC | 42.001 | 100.207 | 102.087 | 97.890 |
| 32 | Reconstructed moments | 51.806 | 103.089 | 112.642 | 87.914 |
| 32 | Carried moments | 21.226 | 53.126 | 74.694 | 90.464 |
| 64 | Split PLIC | 8.103 | 21.776 | 28.784 | 20.677 |

Doubling the contour from 4096 to 8192 points changes any of the reference
fraction fields by at most 5.635e-06 m² in integrated absolute difference,
or 0.0080% of the original disk area.
The area integrated over the grid agrees with the independent polygon
shoelace formula within 1e-13 m². A streamline-invariant check and
initial direction check exercise the material point integrator.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reversing_vortex.py --cells 16 32 --reference-vertices 4096
python scripts/verify_hysing_reversing_vortex.py --cells 64 --methods split_plic --reference-vertices 4096
python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --methods split_plic --reference-vertices 8192
python -m pytest -q tests/test_hysing_reversing_vortex.py
```

[Intermediate shape errors and reference refinements](artifacts/leg_hysing/reversing_vortex_material_contours.json)

## Time-step sensitivity with split PLIC

Hold spatial resolution and the 4096-point reference fixed. Use three bounds on the nominal Courant number U Δt/h. The table shows the terminal misassigned area divided by the initial disk area, in percent. Each column ends at exactly 8 s.

| Cells per side | 0.5 | 0.25 | 0.125 |
|---:|---:|---:|---:|
| 16 | 146.700 | 146.054 | 158.840 |
| 32 | 92.038 | 97.890 | 93.722 |
| 64 | 17.634 | 20.677 | 22.008 |

On the 64² grid the error rises from 17.634% to 22.008% as the time step decreases. Each step reconstructs the interface, so this refinement changes the number of reconstructions as well as the time increment. Time-step refinement alone does not resolve the observed distortion. The largest area drift across the nine runs stays below 6e-15 m².

```sh
for c in 0.5 0.125; do
  python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --methods split_plic --reference-vertices 4096 --max-courant "$c"
done
```

[Time-step controls and all four observation times](artifacts/leg_hysing/reversing_vortex_courant.json)

## Velocity variation across each face

All three split PLIC runs use the same MAC face mean speeds, alternating sweep order, bounded fluxes, nominal Courant number 0.25 and initial circle fractions. Two additional runs reconstruct a limited tangential velocity slope from neighbouring face means. One applies a constant normal speed on each half of the face. The other integrates the affine profile across the swept liquid polygon. The two reconstructions preserve the full-face mean.

For an independent local flux control on a unit face, let the dimensionless normal displacement be C(y) = −0.1 + 0.8y. Liquid covers 0 ≤ y ≤ 0.3 and the displacement changes sign at 0.125. The positive liquid transfer is the triangle integral 0.5 × (0.3 − 0.125) × 0.14 = 0.01225 cell areas. The counterflow regression checks this integral on both face orientations.

The four error columns measure the absolute difference from the independent material contour as a percentage of the initial disk area. At 8 s the reference is the exact initial disk.

| Cells per side | Face velocity | 2 s (%) | 4 s (%) | 6 s (%) | 8 s (%) | Peak area drift (m²) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Face mean | 106.722 | 142.219 | 138.031 | 146.054 | 2.288e-15 |
| 16 | Two half-face means | 105.014 | 138.498 | 139.752 | 157.016 | 2.379e-15 |
| 16 | Linear profile | 103.892 | 139.148 | 136.254 | 151.566 | 2.220e-15 |
| 32 | Face mean | 42.001 | 100.207 | 102.087 | 97.890 | 3.013e-15 |
| 32 | Two half-face means | 43.596 | 98.406 | 103.608 | 91.036 | 3.434e-15 |
| 32 | Linear profile | 43.228 | 98.589 | 102.676 | 90.062 | 2.809e-15 |
| 64 | Face mean | 8.103 | 21.776 | 28.784 | 20.677 | 3.076e-15 |
| 64 | Two half-face means | 8.321 | 22.858 | 28.432 | 18.731 | 3.420e-15 |
| 64 | Linear profile | 8.405 | 23.514 | 28.104 | 18.897 | 2.876e-15 |

At 64² the half-face and affine profiles reduce the return error, while both increase the error at peak stretch (4 s). At 16² both increase the return error. These comparisons isolate face velocity integration in a prescribed flow. They do not establish an improvement of the coupled bubble trajectory.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --methods split_plic split_plic_halves split_plic_linear --reference-vertices 4096
python -m pytest -q tests/test_hysing_reversing_vortex.py tests/test_vof_plic_interface.py
```

[Inputs, time samples, contour refinement and all nine runs](artifacts/leg_hysing/reversing_vortex_face_profiles.json)

## Contour in the discrete velocity field

Construct a lowest-order Raviart–Thomas velocity in each square from the same MAC face means as the split calculations. Within a cell u is affine in x alone and v is affine in y alone. The normal component is continuous across a shared face. The sum of the two slopes is the finite-volume divergence, zero here to roundoff. The tangential component may jump across a face. This specifies one continuous-time velocity reconstruction consistent with the sampled fluxes.

Move material markers in this field without repeatedly reconstructing the phase indicator. Use the exact modulation integral from the prescribed vortex, and integrate each component separately up to the next face crossing. For a local slope a and starting speed w, displacement over time t is w expm1(at)/a, with limit wt. The cell-exit time follows by inversion. A regression checks a global affine stagnation flow against its exponential solution across several cell crossings. A second check changes tangential speed at a face.

Compare corresponding markers with DOP853 trajectories in the continuous analytical vortex. Intersect each contour with the same grid to measure the integrated absolute difference of the gas fractions. The table uses 8192 markers.

| Cells per side | Time (s) | Marker RMS distance (mm) | Fraction error (% initial area) |
|---:|---:|---:|---:|
| 16 | 2 | 43.2677 | 22.3971 |
| 16 | 4 | 61.2124 | 25.5620 |
| 32 | 2 | 12.6770 | 7.5866 |
| 32 | 4 | 18.1646 | 10.5657 |
| 64 | 2 | 4.3962 | 2.5417 |
| 64 | 4 | 6.5297 | 3.7236 |

Doubling the contour to 16384 markers changes the reported fraction error by at most 0.00074 percentage points. Tracing the discrete markers back with reversed velocity recovers the original positions to 1.338e-14 m. At 64² and 4 s the MAC trajectory error is 3.7236% versus 21.776% in the split face-mean calculation. The two methods represent the interface and advance it differently. Subtracting the two absolute errors does not isolate a reconstruction error.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_vortex_mac_trajectories.py --cells 16 32 64 --vertices 8192
python scripts/verify_vortex_mac_trajectories.py --cells 16 32 64 --vertices 16384
python -m pytest -q tests/test_vortex_mac_trajectories.py tests/test_hysing_reversing_vortex.py
```

[Marker distances, reference contour comparisons, reversal checks and refinement](artifacts/leg_hysing/reversing_vortex_mac_trajectories.json)

## Bicubic stream function from the same MAC fluxes

On a simply connected rectangular grid, integrate the face fluxes to the vertices, with ψ = 0 at the lower left corner. The convention is u = −∂ψ/∂y and v = ∂ψ/∂x. A single-valued vertex potential exists when the face fluxes balance. A bicubic tensor-product spline interpolates these vertex values. Its differentiated velocity is divergence-free and the integral on each original face is the endpoint potential difference. This reconstruction requires NumPy and SciPy and at least three cells per axis. It assumes a smooth velocity between the faces.

Tests recover a prescribed bicubic polynomial on a rectangular grid and integrate the reconstructed speed with independent Gauss quadrature on every full and half face of a second field. In the vortex, compare spline trajectories with the analytical-velocity reference using 8192 matched circle markers. Shape error is the integral of the absolute fraction difference, normalized by the initial disk area.

| Cells per side | Time (s) | Lowest-order MAC shape error (%) | Bicubic shape error (%) | Bicubic marker RMS (mm) |
|---:|---:|---:|---:|---:|
| 16 | 2 | 22.39708 | 0.09372 | 0.27635 |
| 16 | 4 | 25.56202 | 0.13124 | 0.44668 |
| 32 | 2 | 7.58658 | 0.00671 | 0.01195 |
| 32 | 4 | 10.56567 | 0.00990 | 0.01745 |
| 64 | 2 | 2.54169 | 0.00058 | 0.00100 |
| 64 | 4 | 3.72362 | 0.00087 | 0.00149 |

Doubling the paired contour resolution from 4096 to 8192 changes the reported bicubic shape errors by at most 3.4295e-06 percentage points. Each comparison uses the same circle labels for the computed and reference polygons, so common polygon interpolation errors can cancel. The archive also reports the change of the computed polygon alone when its marker count doubles. On the 64² grid, using 1024 markers and tightening the DOP853 relative tolerance from 1e-10 to 1e-12 changes the shape error by at most 1.77146e-07 percentage points.

For split PLIC, use the difference between the face midpoint and vertex potentials to recover the two half-face mean speeds. Compare with two speeds reconstructed from a limited tangential slope. This uses the same PLIC cuts, Courant bound (0.25), and sweep ordering. The table gives shape errors as a percentage of the initial disk area.

| Cells per side | Limited, 4 s | Bicubic, 4 s | Limited, 8 s | Bicubic, 8 s |
|---:|---:|---:|---:|---:|
| 16 | 138.498 | 136.177 | 157.016 | 155.211 |
| 32 | 98.406 | 99.346 | 91.036 | 91.762 |
| 64 | 22.858 | 22.849 | 18.731 | 18.728 |

The spline improves trajectories in the prescribed smooth flow. In split transport the two schemes have similar errors at 64², and the ordering varies with time and grid size. Neither calculation establishes an accuracy gain in the coupled density-jump problem.

```sh
python -m pip install -e '.[benchmark]' pytest
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for m in 2048 4096 8192; do
  python scripts/verify_vortex_mac_trajectories.py --vertices "$m" --reconstruction bicubic
done
for tol in 1e-10 1e-12; do
  python scripts/verify_vortex_mac_trajectories.py --cells 64 --vertices 1024 --reconstruction bicubic --spline-rtol "$tol"
done
python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --methods split_plic_spline_halves --reference-vertices 4096
python -m pytest -q tests/test_mac_stream_function.py tests/test_vortex_mac_trajectories.py tests/test_hysing_reversing_vortex.py tests/test_vof_plic_interface.py
```

[Paired contours, integrator sensitivity and split transport results](artifacts/leg_hysing/reversing_vortex_bicubic_stream.json)

## Refining the velocity within a PLIC face

With `subface_velocities=True`, the normal speeds supplied to `advect_plic` have a final axis of N equal-width strips, ordered by increasing transverse coordinate. Their arithmetic mean provides the mixture flux and the directional compression term. Each strip uses the local sign to select its donor and intersects the donor PLIC plane with its swept rectangle. The directional CFL bound applies to every strip. The ledger retains the positive gas and liquid transfers as well as the net gas transfer.

For an independent counterflow control, wet the lower 30% of a unit face. The signed Courant profile is C(y) = 0.8(y − 0.23)(y − 0.74). Each strip receives the exact mean of this polynomial. For the continuous profile, the positive liquid transfer integrates C from 0 to 0.23, the positive gas transfer from 0.74 to 1, and the signed gas transfer from 0.3 to 1. The transfers are fractions of one cell area. The analytical integrals are respectively 0.014036133, 0.018477333, 0.001698667. Both face orientations agree. At 2 strips the signed gas error is 0.0104800 cell areas, falling to 0.0010800 at 4 and 0.000005684 at 64. Finite strip refinement can place a zero or the phase boundary inside a strip, so successive errors need not decrease strictly.

In the vortex, use the same bicubic stream function, grid, exact initial circle, continuous material contour and Courant bound (0.25) for each run. Only the partition of each face changes. The table reports shape errors as percentages of the initial disk area.

| Grid | 4 s, 2 strips | 4 s, 4 strips | 4 s, 8 strips | 8 s, 2 strips | 8 s, 4 strips | 8 s, 8 strips |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 136.177 | 136.937 | 137.588 | 155.211 | 154.405 | 154.394 |
| 32 | 99.346 | 98.642 | 98.715 | 91.762 | 90.518 | 90.515 |
| 64 | 22.849 | 23.426 | 23.536 | 18.728 | 18.905 | 18.823 |

The coupled Hysing trajectory requires its own comparison when selecting a face partition.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_quadratic_subface_flux.py
for n in 4 8; do
  python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --reference-vertices 4096 --methods split_plic_spline --spline-subfaces "$n"
done
python -m pytest -q tests/test_vof_plic_interface.py tests/test_mac_stream_function.py tests/test_hysing_reversing_vortex.py tests/test_vortex_mac_trajectories.py
```

[Analytical counterflow and vortex refinement data](artifacts/leg_hysing/equal_subface_plic.json) · [Two-strip baseline](artifacts/leg_hysing/reversing_vortex_bicubic_stream.json)

## Integrating a continuous quadratic face profile

Set `quadratic_face_flux=True` and supply the normal speeds at transverse coordinates 0, 0.5 and 1 on each face. The resulting parabola can reverse direction twice inside one face. Simpson's rule gives its exact mean mixture flux. The CFL check includes the parabola's interior extremum. For each direction of transport the liquid interval lies between the face, the swept strip boundary, and the donor PLIC plane. Partition the face at all real intersections of these boundaries. On each interval the wet width is at most quadratic and two Gauss points integrate it exactly. The signed flux and the two positive-direction phase transfers are recorded separately.

For the preceding wet-face example with two internal velocity zeros, the largest error across both orientations and all three analytical fluxes is 2.429e-17 cell areas. The eight-strip signed gas error was 5.30e-4 cell areas. Oblique donor cuts, degenerate linear cases in the root calculation, and an interior CFL peak are exercised by the regression suite.

Hold the bicubic stream function and MAC grid fixed in the full vortex. Its normal speed is quadratic along each face. Compare eight strip means with direct integration of the continuous profile. Errors are percentages of initial disk area.

| Grid | 4 s, 8 strips | 4 s, quadratic | 8 s, 8 strips | 8 s, quadratic |
|---:|---:|---:|---:|---:|
| 16 | 137.5882 | 137.7602 | 154.3942 | 154.1796 |
| 32 | 98.7150 | 98.6825 | 90.5151 | 90.6549 |
| 64 | 23.5360 | 23.5355 | 18.8229 | 18.9090 |

Exact integration removes the local face quadrature error for the prescribed parabola and donor plane. The whole-vortex result still includes repeated interface reconstruction and directional splitting.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_quadratic_subface_flux.py --quadratic
python scripts/verify_hysing_reversing_vortex.py --cells 16 32 64 --methods split_plic_quadratic --reference-vertices 4096
python -m pytest -q tests/test_vof_plic_interface.py tests/test_mac_stream_function.py tests/test_hysing_reversing_vortex.py tests/test_vortex_mac_trajectories.py
```

[Analytical control and three grid histories](artifacts/leg_hysing/quadratic_face_plic.json)
