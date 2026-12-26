# Pure-capillary dispersion in the atmospheric tank

In a 0.1 m wide, 1 m high tank, release a standing cosine of wavelength 0.1 m at a mean liquid depth of 0.5 m. Set gravity to zero and surface tension to 0.074 N/m. Liquid density is 1000 kg/m³ and liquid kinematic viscosity is 10⁻⁶ m²/s. The atmospheric pressure datum, no-slip floor and impermeable slip sides match the existing wave verification. The finite-depth small-amplitude frequency is 4.28436 rad/s from ω² = σk³ tanh(kh)/ρ. The weak-viscosity amplitude decay target is 0.007896 s⁻¹. The targets neglect the air inertia. The initial steepness kA is 0.314 for the original 5 mm release and 0.0314 for the 0.5 mm release. [Existing benchmark and controls](CAPILLARY-WAVE-SIGNAL.md)

A vertical liquid inventory H gives signed graph curvature −H″/(1+H′²)³ᐟ². In the optional `graph_height` model a three-column centred stencil uses the complete column when each column has a single 0.5 crossing of the same orientation. For other stencils it retains the existing local adaptive height estimate. This allows a diffuse but single-valued wave to use its column inventory. An overturned or disconnected surface can violate the graph assumption before a second crossing is resolved. Even reflection at the sidewalls gives the horizontal tangent of this standing cosine.

## Response on release

A single projection from rest gives the vertical velocity at the flat equilibrium elevation. Project that velocity onto the initial cosine and divide by the time step and prescribed amplitude. Linear theory gives −18.36 s⁻² for this ratio. The archive contains two amplitudes, four vertical resolutions, two horizontal resolutions and the two wall treatments. For the 0.05 mm amplitude and 20 cells per wavelength, the two curvature models give the same errors to the precision shown. A half-time-step regression checks the acceleration at 120 rows. [Release coefficients and full wave histories](artifacts/atmospheric_capillary_graph.json)

| Vertical cells | Release error, standard walls | Release error, reflected walls |
|---:|---:|---:|
| 30 | −42.62% | −32.02% |
| 60 | −26.50% | −12.93% |
| 120 | −19.78% | −4.99% |
| 240 | −17.78% | −2.62% |

## Frequency and damping through three theoretical periods

All runs below use right-angle wall reflection. The solver's historical `upwind` selector uses blended phase transport. The separate PLIC option transports geometric liquid fractions. Its optional compression correction uses the same phase indicator in both split sweeps, excluding the atmospheric top row. The phase solver closes the upper normal phase flux, whereas pressure projection permits a normal velocity there. The two directional divergences still sum to zero in the interior up to the pressure residual. Masking the top row avoids an artificial mass source when that row contains liquid. This model retains the phase solver's closed upper transport boundary.

| Mesh | Amplitude (mm) | Curvature | Phase transport | Crossings | Frequency error | Damping rate (s⁻¹) |
|---:|---:|---|---|---:|---:|---:|
| 20 × 30 | 5.0 | adaptive_height | upwind | 4 | -33.21% | 0.07626 |
| 20 × 120 | 5.0 | adaptive_height | upwind | 5 | -21.93% | 0.26757 |
| 20 × 30 | 5.0 | graph_height | upwind | 4 | -32.29% | 0.00335 |
| 20 × 120 | 5.0 | graph_height | upwind | 5 | -14.34% | 0.04060 |
| 20 × 30 | 5.0 | graph_height | plic | 5 | -24.90% | 0.16372 |
| 20 × 120 | 5.0 | graph_height | plic | 5 | -10.04% | 0.24701 |
| 20 × 30 | 5.0 | graph_height | plic + compression | 5 | -20.69% | 0.02821 |
| 20 × 120 | 5.0 | graph_height | plic + compression | 6 | -5.21% | 0.20903 |
| 20 × 240 | 5.0 | graph_height | plic + compression | 6 | -2.80% | 0.22123 |
| 20 × 30 | 0.5 | graph_height | upwind | 5 | -19.57% | 0.00244 |
| 20 × 120 | 0.5 | graph_height | upwind | 6 | -5.18% | 0.00343 |
| 20 × 240 | 0.5 | graph_height | upwind | 6 | -2.86% | 0.00550 |
| 20 × 30 | 0.5 | graph_height | plic + compression | 5 | -17.62% | 0.00662 |
| 20 × 120 | 0.5 | graph_height | plic + compression | 6 | -2.59% | 0.02313 |
| 20 × 240 | 0.5 | graph_height | plic + compression | 6 | -1.19% | 0.03181 |
| 40 × 240 | 5.0 | graph_height | plic + compression (AMG) | 6 | -2.39% | 0.23262 |
| 80 × 240 | 5.0 | graph_height | plic + compression (AMG) | 6 | -2.29% | 0.23525 |
| 40 × 240 | 5.0 | graph_height | plic + compression | 6 | -2.39% | 0.23262 |
| 40 × 240 | 0.5 | graph_height | upwind | 6 | -2.47% | 0.00378 |
| 40 × 240 | 5.0 | graph_height | upwind | 6 | -8.04% | 0.08807 |

The original 20 × 120 calculation with adaptive heights and the historical wall treatment has a frequency error of −58.36%. Comparing at the same 5 mm amplitude separates wall treatment, curvature and transport. The reduced-amplitude rows test the linear reference closer to its regime of validity.

At 20 × 120 and 5 mm amplitude, adding atmospheric PLIC compression changes the frequency error from −10.04% to −5.21%. The fitted decay rate is 0.20903 s⁻¹, well above the 0.007896 s⁻¹ weak-viscosity reference. At 0.5 mm amplitude, blended transport with the graph estimator reaches a −2.86% frequency error on 20 × 240, with a fitted decay of 0.00550 s⁻¹. Neither pair meets both existing frequency and damping targets.

At the original 5 mm amplitude, the compressed PLIC calculation on 20 × 240 gives six zero crossings and meets the 5% frequency criterion with a signed error of −2.80%. Its maximum sampled relative area drift is 1.89 × 10⁻¹⁵. The fitted decay of 0.22123 s⁻¹ is 28 times the theoretical rate and exceeds the 10% damping tolerance.

## Damping controls

Set both phase viscosities to zero and retain the original 5 mm release, geometric transport, reflected column curvature and atmospheric projection. Separately, evaluate an exact oscillator released from rest at the recorded sample times using the measured angular frequency and the analytical decay. Fit the same peak estimator to this exact signal to quantify sampling bias. Finite-amplitude oscillations can also transfer energy out of the measured fundamental mode, so these rates describe modal decay. [Inviscid wave histories](artifacts/atmospheric_capillary_inviscid.json)

| Mesh | Courant limit | Steps | Inviscid modal decay (s⁻¹) | Exact-signal sampling bias (s⁻¹) |
|---|---:|---:|---:|---:|
| 20 × 30 | 0.2 | 541 | 0.02981 | +0.00086 |
| 20 × 120 | 0.2 | 541 | 0.26280 | -0.00021 |
| 20 × 240 | 0.2 | 721 | 0.37049 | +0.00017 |
| 20 × 240 | 0.1 | 1520 | 0.37047 | +0.00015 |
| 20 × 240 | 0.05 | 11011 | 0.37088 | +0.00013 |

On the 20 × 240 mesh with physical viscosities, the exact sampled oscillator biases the fitted rate by +0.00119 s⁻¹. The measured excess over theory is 0.21333 s⁻¹. Removing both viscosities yields 0.37049 s⁻¹ at the original Courant limit. On 40 × 240 with physical viscosities, Jacobi and AMG both give 0.23262 s⁻¹ over 1,561 steps. Increasing the resolution to 80 columns gives 0.23525 s⁻¹. Reducing the Courant limit fourfold in the inviscid 20 × 240 case changes decay by less than 0.0004 s⁻¹.

## Wave energy

At each observation, integrate kinetic energy over staggered face volumes with phase density and measure surface excess energy from the piecewise linear column-height graph. Reflected sidewalls close each end of the graph. The analytical initial surface energy integrates the prescribed continuous cosine independently using 8,192 midpoint samples. Values refer to one metre of out-of-plane thickness. The final columns give fractions of initial discrete energy after three analytical periods. These diagnostics assume a single-valued free surface. [Energy components and signed mode histories](artifacts/atmospheric_wave_energy.json)

| Mesh | Liquid ν (m²/s) | Initial energy (J/m) | Initial reference (J/m) | Final kinetic fraction | Final surface fraction | Final total fraction |
|---|---:|---:|---:|---:|---:|---:|
| 20 × 120 | 0.0e+00 | 0.00017647 | 0.00017934 | 0.2644 | 0.0386 | 0.3030 |
| 20 × 240 | 0.0e+00 | 0.00017647 | 0.00017934 | 0.2523 | 0.0235 | 0.2758 |
| 20 × 30 | 0.0e+00 | 0.00017647 | 0.00017934 | 0.4101 | 0.4415 | 0.8516 |
| 20 × 120 | 1.0e-06 | 0.00017647 | 0.00017934 | 0.2168 | 0.0586 | 0.2754 |
| 20 × 240 | 1.0e-06 | 0.00017647 | 0.00017934 | 0.1206 | 0.1114 | 0.2321 |
| 20 × 30 | 1.0e-06 | 0.00017647 | 0.00017934 | 0.4041 | 0.4453 | 0.8494 |

On 20 × 240 after three analytical periods, the inviscid calculation retains 27.58% of its initial resolved energy. Kinetic energy accounts for 25.23 percentage points and surface energy for 2.35. With physical viscosities the corresponding total is 23.21%. The phase-density contribution has now been measured at each step. [Momentum transport and energy changes](CAPILLARY-MOMENTUM-TRANSPORT.md)

## Variational curvature

The optional `graph_variational` curvature differentiates the length of the piecewise linear surface with respect to liquid column volume. Each column receives the difference of the vertical unit tangents of the two adjacent segments, divided by the column width. A regression independently differentiates the polygon length using automatic differentiation, including the two reflected endpoints. Columns with multiple phase crossings retain the adaptive height fallback. The table pairs conventional graph curvature with the variational option under otherwise identical settings. [Variational curvature wave histories](artifacts/atmospheric_variational_curvature.json)

| Mesh | Viscosity | Modal decay, original / variational (s⁻¹) | Final energy fraction, original / variational |
|---|---|---:|---:|
| 20 × 30 | viscous | 0.02821 / 0.02835 | 0.8494 / 0.8488 |
| 20 × 30 | inviscid | 0.02981 / 0.02996 | 0.8516 / 0.8510 |
| 20 × 120 | viscous | 0.20903 / 0.20893 | 0.2754 / 0.2751 |
| 20 × 120 | inviscid | 0.26280 / 0.26288 | 0.3030 / 0.3023 |
| 20 × 240 | viscous | 0.22123 / 0.22121 | 0.2321 / 0.2321 |
| 20 × 240 | inviscid | 0.37049 / 0.37052 | 0.2758 / 0.2754 |

## Atmospheric pressure projection

The optional CPU algebraic multigrid (AMG) preconditioner uses the pressure fixed at the atmospheric top face. A discrete manufactured solution with pressure proportional to (1 + 0.25 cos(2πx/L)) cos(πy/(2H)) tests absolute pressure recovery across the liquid–gas density jump. The predicted velocity includes the top-face pressure gradient over half a cell. Its corrected value is analytically zero at every face.

| Mesh | Jacobi iterations | AMG iterations | AMG maximum pressure error (Pa) | AMG maximum divergence (s⁻¹) |
|---|---:|---:|---:|---:|
| 20 × 30 | 255 | 9 | 4.54 × 10⁻¹¹ | 4.87 × 10⁻¹⁰ |
| 20 × 120 | 300 | 9 | 7.05 × 10⁻¹¹ | 3.49 × 10⁻¹⁰ |
| 20 × 240 | 405 | 11 | 4.39 × 10⁻¹⁰ | 2.41 × 10⁻⁹ |

A coupled regression compares every sampled signed amplitude and sample time over the first tenth of a period against the Jacobi run with a 10⁻¹⁰ absolute tolerance. [Manufactured pressure and continuity measurements](artifacts/atmospheric_pressure_amg.json)

## Equal-density pressure projection

In the equal-density Prosperetti tank, the pressure coefficients remain constant as the interface moves. The CPU solver reuses the AMG hierarchy when the face coefficients, diagonal and pressure gauge match. A checkpoint rebuilds the hierarchy on its first pressure solve. Variable-density Hysing runs continue to build a preconditioner from the current density field.

For each square grid, two solvers advanced the same wave for 40 steps with alternating execution order. Reuse reduced hierarchy builds from 40 to 1. The maximum absolute differences in pressure, velocity and phase fraction and the largest CG iteration-count difference were all zero on each grid. Median step times after startup were 26 versus 46 ms at 32 × 32, 32 versus 55 ms at 64 × 64 and 95 versus 134 ms at 128 × 128. Timings depend on CPU load. [Paired measurements](artifacts/constant_pressure_amg.json)

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for nx in 40 80; do
  python scripts/verify_capillary_mode_signal.py --nx "$nx" --ny 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --atmospheric-plic-compression --pressure-preconditioner amg
done
python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --atmospheric-plic-compression --pressure-preconditioner amg --inviscid
python scripts/verify_capillary_envelope_sampling.py docs/GAP-FVM-TWOPHASE/artifacts/atmospheric_capillary_inviscid.json
for curvature in graph_height graph_variational; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature "$curvature" --vof-scheme plic --pure-capillary --atmospheric-plic-compression --pressure-preconditioner amg
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --right-angle-sidewalls --curvature "$curvature" --vof-scheme plic --pure-capillary --atmospheric-plic-compression --pressure-preconditioner amg --inviscid
done
for cfl in .1 .05; do
  python scripts/verify_capillary_mode_signal.py --ny 240 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary --atmospheric-plic-compression --pressure-preconditioner amg --inviscid --cfl "$cfl"
done
python scripts/verify_atmospheric_pressure_amg.py  # requires tensorfvm[amg]
python scripts/verify_constant_pressure_amg.py --cells 32 64 128 --steps 40
python scripts/verify_capillary_release.py
for c in adaptive_height graph_height; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 --periods 3 --right-angle-sidewalls --curvature "$c" --pure-capillary
done
python scripts/verify_capillary_mode_signal.py --ny 30 120 --periods 3 --right-angle-sidewalls --curvature graph_height --vof-scheme plic --pure-capillary
python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --amplitude .0005 --right-angle-sidewalls --curvature graph_height --pure-capillary
for a in .005 .0005; do
  python scripts/verify_capillary_mode_signal.py --ny 30 120 240 --periods 3 --amplitude "$a" --right-angle-sidewalls --curvature graph_height --vof-scheme plic --atmospheric-plic-compression --pure-capillary
  python scripts/verify_capillary_mode_signal.py --nx 40 --ny 240 --periods 3 --amplitude "$a" --right-angle-sidewalls --curvature graph_height --pure-capillary
done
python -m pytest -q tests/test_two_phase_curvature.py tests/test_height_function_curvature.py tests/test_vof_plic_interface.py tests/test_vof_free_surface_verification.py
```
