# Kinetic energy and angular modes of the oscillating drop

Release an inviscid, equal-density, initially elliptical drop with equivalent radius 0.125 m, surface tension 1 N/m and logarithmic axis stretch ε. The domain is a closed square with side four diameters. The unbounded circular mode supplies an independent small-amplitude reference. Finite deformation and the walls affect the exact solution in the square. [Energy samples, release spectra and normalization controls](artifacts/leg_hysing/capillary_mode_energy.json)

## Release acceleration

Sample the MAC velocity at 4,096 points on the original ellipse after the first step. Divide by the step duration, project onto the exact ellipse normal and normalize by Rεω². Resolve sine and cosine harmonics in the ellipse parameter angle. Each entry below gives the signed cosine coefficient of mode two and the RMS remaining after removing both quadrupole components. Linear circular theory predicts −1 and 0. The analytic column imposes the initial ellipse curvature on the same diffuse MAC force and projection. The table uses ε = 0.04. The archive also contains ε = 0.02 and the first twelve angular harmonics.

| Cells per diameter | Analytic curvature | Aligned | Matched work | Height/facet | Direct facet stress |
|---:|---:|---:|---:|---:|---:|
| 8 | -0.796 / 0.142 | -0.604 / 0.144 | -0.780 / 0.170 | -0.785 / 0.211 | -3.565 / 22.933 |
| 16 | -0.894 / 0.156 | -0.836 / 0.162 | -0.885 / 0.160 | -0.898 / 0.177 | -2.576 / 68.523 |
| 32 | -0.945 / 0.142 | -0.930 / 0.148 | -0.950 / 0.152 | -0.947 / 0.152 | 1.592 / 253.379 |
| 64 | -0.972 / 0.159 | -0.968 / 0.164 | -0.974 / 0.163 | -0.973 / 0.173 | -0.860 / 1100.299 |

At 64 cells per diameter the aligned quadrupole amplitude and residual approach the discrete analytic-curvature control. The direct stress has a residual over a thousand times the linear acceleration scale. An initial quadrupole coefficient alone misses this effect.

## Full-cycle velocity field

For unit deformation rate the circular flow has streamfunction xy inside the drop and R⁴xy/r⁴ outside, with coordinates measured from the centre. Differences at face endpoints give exact face averages and zero discrete divergence. Use the MAC kinetic-energy inner product to fit the signed deformation rate at 24 equally spaced times. The residual kinetic energy measures velocity orthogonal to this particular mode. Wall effects, finite-amplitude motions and numerical errors can all contribute.

The kinetic norm in the full plane is πR⁴(ρᵢ + ρₒ)/4. Integrating the exterior velocity beyond the square of side L subtracts ρₒR⁸(2/L)⁴(2 + 3π/4)/8. The discrete norm is 16.81% low at 8 cells per diameter and 1.56% low at 64. The exact circular reference field is restricted to the box for this normalization. Project each simulation using the discrete norm. Normalize the energy by the initial *linear* excess surface energy 3πσRε²/2. The reference kinetic energy reaches one at a quarter period and zero at a full period. Entries use the physical time of the reference period even if the computed oscillation drifts in phase.

| Cells per diameter | Closure | Shape waveform RMS | Quarter-period kinetic | End mode kinetic | End residual kinetic | End total kinetic |
|---:|---|---:|---:|---:|---:|---:|
| 8 | aligned | 0.731 | 1.250 | 11.433 | 17.664 | 29.097 |
| 8 | matched | 4.421 | 1.713 | 13.978 | 23.187 | 37.165 |
| 8 | height_facet | 0.420 | 1.179 | 0.186 | 18.964 | 19.150 |
| 8 | plic_height | 0.542 | 0.672 | 0.061 | 0.084 | 0.144 |
| 8 | plic_component | 0.273 | 1.091 | 1.347 | 6.092 | 7.439 |
| 8 | elvira | 0.168 | 1.106 | 1.018 | 5.302 | 6.319 |
| 16 | plic_height | 0.144 | 0.924 | 0.061 | 0.014 | 0.075 |
| 16 | plic_component | 1.788 | 6.609 | 3.578 | 28.533 | 32.111 |
| 16 | elvira | 0.909 | 5.181 | 0.246 | 27.084 | 27.330 |

The aligned and matched branches use transported phase moments. The height_facet and elvira branches transport the same moments while obtaining curvature from the volume fraction. The plic_height and plic_component controls use native PLIC phase transport with the same respective volume-fraction curvature and donor momentum. The energy partitions use equal positive face masses and sum to the directly measured total, to roundoff.

```sh
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_moment_drop_release.py --release-spectrum --cpd 8 16 32 64 --box 4 --deformation .02 .04
python scripts/verify_moment_drop_release.py --full-cycle --mode-energy --cpd 8 --box 4 --deformation .04 --models aligned matched height_facet plic_height plic_component elvira
```
