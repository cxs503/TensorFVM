# Impulsive buoyancy in the closed Hysing box

For the Case 2 densities the initial gas acceleration in the standard closed rectangle is approximately **0.638668 m/s²**. The unbounded 2-D circle gives **0.978042 m/s²**. The walls account for about 35% of the unbounded value. A finite-volume calculation at 64 cells per diameter gives a −0.0212% discrepancy against the box reference. The corresponding Case 1 discrepancy is −0.658%.

## Independent two-fluid reference

At release the velocity is zero, so the initial viscous and inertial transport terms vanish. The interface is circular with constant curvature. The control sets surface tension to zero to remove curvature reconstruction errors. The accelerations in the two fluids are gradients of harmonic potentials. At each wall the outer potential has zero normal derivative. On the circle, normal acceleration and pressure are continuous. With length scaled by radius, potential scaled by radius times gravity, and q = ρgas / ρliquid, the circle conditions are

```text
∂r φout = ∂r φin
φout − q φin = −(1 − q) sin θ + constant.
```

The reference uses regular Fourier harmonics inside the circle and exterior multipoles reflected evenly in the four walls. The constant potential is immaterial. Midplane symmetry permits sine harmonics of odd order and cosine harmonics of even order. Normal matching determines the interior coefficients from the exterior normal derivative. Enforcing pressure continuity in each Fourier mode then fixes the exterior solution. By the mean-value property of harmonic functions, the mean vertical acceleration inside the disk equals its value at the centre. Only the first sine coefficient contributes there. In free space the interior dipole and the decaying exterior dipole give the closed form g(1−q)/(1+q).

The reported box references use 16 angular modes and 32 layers of wall images. Doubling the image layers from 16 to 32 changes the Case 2 standard-box acceleration by 0.00000456 m/s². The maximum sampled wall-normal residual at 32 layers is 0.00000391 in units of gravity. The artifact reports separate angular and image refinement and transmission residuals between angular collocation points. A remote-wall limit checks the analytic free-space acceleration for rising and sinking circles. Equal densities give zero acceleration. [Harmonic reference implementation](../../scripts/hysing_initial_potential.py) · [All residuals, references and finite-volume measurements](artifacts/leg_hysing/initial_buoyancy.json)

## Finite-volume projection

Each circle has diameter 0.5 m. The standard rectangle is 1 × 2 m with the centre at (0.5, 0.5) m. Wider boxes scale all centre-to-wall distances while holding the disk and cell size fixed. Each run initializes the exact disk–cell intersection areas. The sealed MAC solver takes one phase-first momentum step from rest. The transported fraction is unchanged on this first step. The acceleration is the resulting gas-averaged velocity divided by Δt = 0.001 s. A regression repeats the impulse at half the time step in reduced pressure variables. The table uses the original cell-centre velocity measurement.

| Density ratio, liquid/gas | Box width in diameters | Box reference (m/s²) | Relative error, 8 cells | 16 cells | 32 cells | 64 cells |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 | 0.540441 | −7.91% | −3.27% | −1.43% | −0.658% |
| 10 | 4 | 0.728354 | −7.30% | −3.02% | −1.32% | −0.610% |
| 10 | 8 | 0.782866 | −7.22% | −2.99% | −1.31% | −0.603% |
| 1000 | 2 | 0.638668 | −3.73% | −0.878% | −0.180% | −0.0212% |
| 1000 | 4 | 0.880453 | −3.50% | −0.821% | −0.167% | −0.0189% |
| 1000 | 8 | 0.952697 | −3.48% | −0.817% | −0.167% | −0.0187% |

These measurements isolate the initial buoyancy and pressure response. Viscous layers, capillarity, transport and changes in shape enter later in the rise. The Case 2 discrepancy at about 0.5 s needs a comparison over that evolving interval. [Independent Hysing trajectory and timing controls](HYSING-SUBCELL-OBSERVABLES.md)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_initial_buoyancy.py
python -m pytest -q tests/test_hysing_gate.py -k 'two_fluid_box or initial_buoyancy'
```
