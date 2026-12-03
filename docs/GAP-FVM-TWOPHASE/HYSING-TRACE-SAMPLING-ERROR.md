# Isolating the readout error in interface acceleration

Use the two initial Hysing disks, gravity alone, and the same native 10 μs pressure impulse and 256 interface directions as the [two-sided trace study](HYSING-INTERFACE-ACCELERATION-JUMP.md). Compare four estimates of the normal and tangential acceleration jumps.

1. Infer the exact interface jump from the regular gas potential and the pressure and velocity transmission conditions.
2. Evaluate the gas and liquid potentials at radial offsets of 2h and 3h and linearly extrapolate. This isolates the radial fit.
3. Evaluate these same potentials at the four native staggered nodes used per component, then perform bilinear interpolation and the same radial fit. Every node is checked to be inside the required phase.
4. Replace analytic face values with the native pressure impulse on the same grid. Subtract step 3 point by point to measure the native-field contribution.

For the liquid potential, subtract the central multipoles and expand the two remaining regular harmonic acceleration components on a ring of radius 2.5 bubble radii; the nearest wall image is four radii away. A 96-point Fourier expansion is checked against direct image sums at 48 independent positions. The gas potential uses regular multipoles directly.

| Case 2, parallel, cells/diameter | Radial fit | MAC interpolation contribution | Combined sampling | Native field contribution | Total |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.183217 | 0.006143 | 0.182690 | 0.196196 | 0.156948 |
| 16 | 0.078968 | 0.003717 | 0.078899 | 0.205443 | 0.197229 |
| 32 | 0.027459 | 0.001170 | 0.027426 | 0.229911 | 0.226818 |
| 64 | 0.008254 | 0.000464 | 0.008270 | 0.177048 | 0.176490 |

Values are tangential-jump RMS errors in m/s². The largest componentwise difference from direct image evaluation was 3.107e-13 m/s². Each difference is formed at each angle before computing its RMS. The terms can reinforce or cancel at individual angles, so the RMS columns do not add. The archive covers 32 configurations with both jump components.

[Full numerical results](artifacts/leg_hysing/acceleration_trace_sampling.json)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_trace_sampling.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/acceleration_trace_sampling.json
```
