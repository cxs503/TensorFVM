# Advance viscous stress and sealed RT0 pressure in a single solve

Pass `dynamic_viscosities=(mu_gas, mu_liquid)` to `project_rt0_velocity`. The velocity and pressure now satisfy the backward-Euler Stokes equations with the [phase-integrated RT0 mass](HYSING-RT0-PHASE-MASS.md). The stiffness uses normal strains at cell centres, symmetric shear at vertices and harmonic viscosity. The vertical walls have zero tangential traction. The horizontal lids default to no slip; set `no_slip_lids=False` for zero shear. Both modes keep zero wall-normal velocity. The Hysing trial retains its previous step estimator for matched comparisons.

In the solenoidal curl space C, solve Cᵀ(M + Δt K)Cψ = Cᵀb, where M is face mass, K the positive viscous stiffness and b the input momentum plus integrated force. Recover the pressure gradient from the residual b − (M + Δt K)Cψ. With no forcing, the initial squared mass norm equals the sum of the final squared norm, the squared norm of the velocity change and twice the time step times the final viscous dissipation.

## Free-slip decaying vortex

Use the unit square and streamfunction sin(πx) sin(πy)/π with kinematic viscosity 0.1 m²/s. In the continuum its amplitude decays as exp(−2π²νt). Sampling the vertex streamfunction and taking face differences gives an exactly divergence-free discrete initial field. Its discrete symmetric-mode rate is λh = 8ν sin²(πh/2) / [h²(2 + cos(πh))/3]. After k equal backward-Euler steps its discrete amplitude is (1 + Δt λh)⁻ᵏ. The second column gives the difference between spatial decay rates. The remaining columns compare the measured amplitude against exp(−λh t) at t = 0.4 s, isolating temporal error.

| Cells per side | Rate error (1/s) | 2 steps | 4 steps | 8 steps | 16 steps |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.0254953 | 0.0608553 | 0.032913 | 0.0171725 | 0.00877951 |
| 16 | 0.00634986 | 0.0602033 | 0.0325487 | 0.0169788 | 0.00867947 |
| 32 | 0.00158594 | 0.0600405 | 0.0324578 | 0.0169305 | 0.0086545 |

Across all twelve vortex runs, the largest face velocity discrepancy from the fully discrete mode is below 2.24×10⁻¹² m/s. At 32 cells per side, halving the last time step reduces the temporal amplitude error from 0.0169305 to 0.00865450.

## Independent two-material Stokes systems

On a 5 × 7 grid with spacing 0.1 m put the material interface at y = 0.237 m. Start with reproducibly generated random faces and take one 0.013 s step. Construct an independent dense velocity–pressure system by phase-wise quadrature for the mass and by applying the existing tensor stress-divergence stencil to individual face basis vectors. Compare both horizontal lid conditions, three gas/liquid viscosity pairs including one inviscid phase and two density-unit systems. Across twelve mixed solves the maximum differences are 6.22×10⁻¹⁵ m/s and 1.87×10⁻¹¹ Pa; the relative energy identity residual is below 3.32×10⁻¹⁶. Viscous dissipation and the velocity update have separate entries in the energy identity. The vortex and layered systems precede a separate moving-interface comparison.

[Decay rates, mixed solves and energy residuals](artifacts/leg_hysing/rt0_stokes_vortex_layers.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_rt0_stokes.py tests/test_rt0_pressure.py
python scripts/verify_rt0_stokes.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_stokes_vortex_layers.json
```
