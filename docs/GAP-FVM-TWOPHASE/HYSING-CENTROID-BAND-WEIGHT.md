# How much of a Hysing mixed cell should follow its neighbours' centroid direction?

Hysing Case 2 starts with a circular gas bubble of diameter 0.5 m. Freeze the simulated staggered velocity at 3 s and place each independent FEATFLOW terminal outline on this field. Both methods receive the same donor area and first moments. Compare their face transfers to integration of the original polygon swept by the same affine face velocities. The [native face test](HYSING-NATIVE-MOMENT-FACE-TRANSFERS.md) describes the polygon clipping, quadrature and units.

In each 3 × 3 neighbourhood, use occupied areas as weights for the covariance of the gas centroids. Multiply the feasible strip weight by the difference between the two covariance eigenvalues divided by their sum. Collinear centroids have contrast one. An isotropic distribution has contrast zero. The remaining reconstruction carries the residual area and both residual first moments. Complete straight-band sections take precedence when the section detector is enabled. The two centroid arms in the native face trial both use the centroid stencil with section detection disabled.

The table gives the sum of absolute swept-area discrepancies in mixed donors, over both axes and transfer directions, in cm². Each row compares reconstructions against one original outline at one grid spacing.

| Cells per diameter | Reference | Centroid strip | Covariance-weighted strip |
|---:|---|---:|---:|
| 16 | TP2D | 1.02882 | 1.00263 |
| 16 | FreeLIFE | 2.00392 | 1.86856 |
| 16 | MooNMD | 1.11810 | 1.25497 |
| 32 | TP2D | 0.21371 | 0.21904 |
| 32 | FreeLIFE | 0.82138 | 0.80253 |
| 32 | MooNMD | 0.16465 | 0.16774 |
| 64 | TP2D | 0.05004 | 0.05083 |
| 64 | FreeLIFE | 0.21644 | 0.21431 |
| 64 | MooNMD | 0.06115 | 0.06370 |

Weighting lowers the FreeLIFE discrepancy on every grid and raises the MooNMD discrepancy on every grid. TP2D changes direction between 16 and 32 cells per diameter. The measurement covers one frozen sweep. The [coupled benchmark](HYSING-COUPLED-CENTROID-BAND-FLUX.md) measures time-dependent bubble motion separately.

## Reproduction and regression

Use the pinned FEATFLOW data and compare a fresh run to the archived values. The regression checks all six reference file digests and the previous control arms. Independent polygon tests cover 192 face profiles per axis and 48 periodic shear cases. The largest shear fraction error is 2.84 × 10⁻¹⁵ or less in cell units. The [archive](artifacts/leg_hysing/anisotropic_centroid_flux.json) includes the dimensional donor-moment errors, native transfers, trial time steps and analytic controls.

```sh
git clone https://github.com/rmuenste/ff-angular reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_anisotropic_centroid_bands.py
python scripts/verify_plic_moment_face_flux.py --anisotropic-bands > planes.json
python scripts/verify_plic_moment_shear.py --anisotropic-bands > shears.json
python scripts/verify_hysing_native_moment_flux.py reference-ff/src/assets/files/bubble2 --cpd 16 32 64 --anisotropic-bands > native.json
python scripts/check_hysing_anisotropic_flux.py native.json planes.json shears.json
```

## A time-dependent 16-to-8-cell replay

Start the exact-disk Case 2 simulation from rest at 16 cells per diameter. At 2.400317321 s, restrict the fine gas and both cell-centred first moments to eight cells per diameter. Drive each coarse reconstruction with the same evolving restricted velocities for 101 accepted steps to 2.5 s. Compare with the restricted terminal fine solution and close the gas flux budget below y = 0.8125 m. The fine phase reference and time history are cross-checked against the separately archived [spline run](artifacts/leg_hysing/restricted_skirt_spline_evolving.json). This comparison measures cumulative transport on a shared velocity field.

| Method | Whole domain area L1 (cm²) | Lower region area L1 (cm²) | Signed lower area error (cm²) | Lower first moment L1, x / y (cm³) |
|---|---:|---:|---:|---:|
| Original moments | 45.05797 | 9.17416 | +1.84380 | 22.76894 / 19.20620 |
| Centroid strip | 38.95917 | 8.35358 | +1.98501 | 21.84938 / 20.09981 |
| Covariance-weighted strip | 39.25050 | 8.42049 | +1.97694 | 21.84020 / 20.03562 |

[Terminal phase bounds, balances and individual errors](artifacts/leg_hysing/evolving_weighted_moment_bands16.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_evolving_moment_bands.py --cpd 16 --anisotropic-bands > evolving-weighted-16.json
python scripts/check_hysing_evolving_moment_bands.py evolving-weighted-16.json
```

## Repeat on the 32-to-16 grid

The fine solution reaches 2.400115269 s before restriction. Use its next 400 accepted velocities through 2.5 s. The reference is the terminal fine solution restricted to the same sixteen-cell-per-diameter mesh. Verify the three flux histories against the independent spline replay inventories with the preceding procedure and change the fine-grid argument to `--cpd 32`.

| Method | Full area L1 (cm²) | Lower area L1 (cm²) | Lower net error (cm²) | Lower moment error x / y (cm³) |
|---|---:|---:|---:|---:|
| Original moments | 23.01158 | 6.29791 | -0.60856 | 4.23963 / 12.90416 |
| Centroid strip | 20.38396 | 4.93490 | -0.81955 | 3.25212 / 9.72644 |
| Weighted strip | 21.01328 | 5.08174 | -0.87779 | 3.11328 / 9.94931 |

[All three histories and flux closure](artifacts/leg_hysing/evolving_weighted_moment_bands32.json)
