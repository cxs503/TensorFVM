# Viscous capillary wave against the Prosperetti amplitude history

This reproduces the equal-density, equal-viscosity capillary-wave case used by Basilisk and Gerris. The square domain has side 2, both layers have depth 1 and density 1, dynamic viscosity is 0.0182571749236 in both phases, surface tension is 1 and gravity is zero. The interface starts at rest with elevation 0.01 cos(2πx), giving two wavelengths across the box. The four walls are impermeable and free-slip. The lower phase is tracked in TensorFVM. The two phases have identical material properties. [Basilisk test definition](https://basilisk.fr/src/test/capwave.c) · [Pinned mirror of the setup](https://github.com/tenglongcong/basiliskCFD/blob/11b5c68731e3facf44b3dfbaaa3b0163f96940b1/basilisk/src/test/capwave.c) · [Pinned reference table](https://github.com/tenglongcong/basiliskCFD/blob/11b5c68731e3facf44b3dfbaaa3b0163f96940b1/basilisk/src/test/prosperetti.h)

The test compares the entire magnitude history at 738 prescribed times, starting at zero and spaced by 0.00304290519077. The source prints dimensionless time using ω₀ = 11.1366559937. Its tabulated time differs from the event cadence by at most 0.000077 on this scale. The bundled CSV transcribes the numerical pairs from the reference header, SHA-256 `5bd86a34b8bbd199dd417e69781db2e53831cbc82d6c0bc68bc5d64f4d68dbf9`. [Reference samples](artifacts/prosperetti_capwave_reference.csv)

TensorFVM records the maximum liquid column elevation above the mean initial depth. This cell-averaged observation underestimates the continuous initial crest on coarse meshes. Basilisk takes the maximum of its height-function interface positions. The solver uses balanced graph curvature, geometric phase transport and the flux-corrected staggered momentum scheme. The normalized RMS is the square root of the mean squared amplitude error divided by the initial amplitude 0.01. [Measured histories and norms](artifacts/prosperetti_capillary_results.json)

| Grid | Cells per wavelength | Integration steps | Initial measured crest | Normalized RMS | Maximum normalized error |
|---|---:|---:|---:|---:|---:|
| 16 × 16 | 8 | 737 | 0.0090041 | 3.389% | 9.959% |
| 32 × 32 | 16 | 737 | 0.0097452 | 2.503% | 4.477% |
| 64 × 64 | 32 | 2211 | 0.0099359 | 0.674% | 1.149% |
| 128 × 128 | 64 | 5896 | 0.0099840 | 0.167% | 0.337% |

![Amplitude and signed error versus dimensionless time](artifacts/prosperetti_capillary_wave.png)

## Sensitivity to momentum flux

Both runs start from the same cell fractions and compare with all 738 published amplitudes at identical times. The donor scheme transports phase mass and staggered momentum consistently. The corrected scheme adds the bounded high-order momentum flux. The last column gives the largest absolute difference between the two measured amplitudes divided by the initial 0.01. [Donor histories and paired errors](artifacts/prosperetti_capillary_momentum.json)

| Grid | Steps, donor / corrected | Donor RMS | Corrected RMS | Maximum paired difference |
|---|---:|---:|---:|---:|
| 16 × 16 | 737 / 737 | 3.1575% | 3.3895% | 1.0458% |
| 32 × 32 | 737 / 737 | 2.6198% | 2.5034% | 1.0892% |
| 64 × 64 | 2211 / 2211 | 0.8544% | 0.6738% | 0.5685% |
| 128 × 128 | 5896 / 5896 | 0.2901% | 0.1669% | 0.2939% |

## Reproduce

From the repository root, install the CPU AMG dependencies and Matplotlib for the figure.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_prosperetti_capillary_wave.py --cells 16 32 64 128 --plot /tmp/prosperetti_capillary_wave.png
python scripts/verify_prosperetti_capillary_wave.py --cells 16 32 64 128 --momentum plic_mass
python -m pytest -q tests/test_hysing_wall_momentum.py tests/test_vof_free_surface_verification.py -k 'wall_diffusion_modes or free_slip_lids or standard_viscous_capillary'
```
