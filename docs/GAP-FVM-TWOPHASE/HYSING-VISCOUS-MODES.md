# Viscous growth and restoration with Hysing Case 2 materials

A two-dimensional cosine interface is released from rest in a sealed 1 m square. The upper and lower densities are 1000 and 1 kg/m³, and their dynamic viscosities are 10 and 0.1 Pa·s. Gravity is 0.98 m/s² and surface tension is 1.96 N/m. Both layers are 0.5 m deep. The horizontal lids enforce no slip and the vertical walls allow tangential slip. Both finite-volume runs use five-column height curvature, right-angle wall reflection and initial steepness 0.04. The experiment isolates growing and restoring perturbations that can occur on a deformed bubble. [Corresponding inviscid controls](HYSING-PLIC-GRAVITY.md)

## Independent linear response

For horizontal wavenumber k and complex Laplace frequency s, the vertical velocity in each layer solves (D²−k²)(D²−q²)w = 0 with q² = k²+ρs/μ. Four exponential solutions per layer span the finite-depth solution. Set w and Dw to zero on each lid. Impose unit w on both sides of the interface and continuity of Dw and μ(D²+k²)w there. These eight conditions determine the velocity coefficients. For the ±k exponentials the pressure is −ρs Dw/k². The ±q exponentials have zero pressure. The jump in −p+2μDw across the interface gives the normal traction per unit velocity Z(s), upper minus lower.

Let K = (ρlower−ρupper)g+σk². The interface velocity for a unit initial displacement is sη̂−1. Normal stress balance gives Z(s)(sη̂−1) = Kη̂. The benchmark inverts η̂ = 1/(s−K/Z) using a Fourier sum with Euler acceleration. The horizontal and vertical finite-volume grids do not enter this calculation. The response assumes linear perturbations and constant material coefficients.

Regressions check the analytical impedance for identical deep layers, the finite-depth inviscid limit with unequal depths and densities, and inversion of a damped cosine. The artifact records inversion refinement at 16, 24 and 32 Euler terms. [Reference implementation](../../scripts/hysing_viscous_mode.py) · [Refinement and time histories](artifacts/leg_hysing/viscous_interface_modes.json)

## Interface amplitude at 0.15 seconds

The table reports signed amplitude divided by initial amplitude. The inviscid references at this time are 1.060472 for mode 6 and 0.927724 for mode 8. The viscous references are closer to the initial amplitude in both cases.

| Cells across box | Mode | Viscous reference | Standard gravity | Facet gravity | Facet minus reference |
|---:|---:|---:|---:|---:|---:|
| 32 | 6 | 1.038331 | 1.030098 | 1.038581 | +0.000250 |
| 32 | 8 | 0.963515 | 0.937299 | 0.951164 | -0.012351 |
| 64 | 6 | 1.038331 | 1.037686 | 1.039679 | +0.001348 |
| 64 | 8 | 0.963515 | 0.955589 | 0.959343 | -0.004173 |
| 128 | 6 | 1.038331 | 1.038630 | 1.039069 | +0.000738 |
| 128 | 8 | 0.963515 | 0.961272 | 0.962099 | -0.001417 |

The 64-cell facet-gravity run predicts 0.959343 for the restoring mode. This is 0.004173 below the viscous reference. Substitution of the inviscid reference would reverse the sign of the apparent error. For mode 6 on this mesh, the standard gravity error is smaller in magnitude than the facet gravity error.

At 128 cells the mode 8 amplitude error with facet gravity reaches −0.001417. Its magnitude decreases by about a factor of three per refinement from 32 to 64 and 64 to 128 cells. For mode 6 the standard treatment gives the closer amplitude on the finest mesh.

## Viscous stress reconstruction

Keep facet gravity and Youngs phase transport fixed. Replace the harmonic vertex shear and cell-average normal viscosity with the existing geometric normal and planar shear viscosities. Only the reconstruction supplying viscous stresses changes between the last two columns. Entries give signed amplitude-ratio error at 0.15 s. [Geometric stress histories](artifacts/leg_hysing/viscous_mode_stresses.json)

| Cells across box | Mode | Harmonic vertex | Youngs stress | ELVIRA stress |
|---:|---:|---:|---:|---:|
| 32 | 6 | +0.000250 | -0.002084 | -0.002084 |
| 32 | 8 | -0.012351 | -0.009555 | -0.009555 |
| 64 | 6 | +0.001348 | -0.000114 | -0.000114 |
| 64 | 8 | -0.004173 | -0.002208 | -0.002208 |
| 128 | 6 | +0.000738 | +0.000099 | +0.000099 |
| 128 | 8 | -0.001417 | -0.000486 | -0.000486 |

On the 64- and 128-cell meshes geometric stresses reduce both modal errors in magnitude. At 128 cells the restoring-mode error decreases from −0.001417 to −0.000486. Both reconstruction choices agree to the displayed precision for these smooth waves. The 32-cell growing mode gives a larger error under geometric stresses.

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_interfacial_mode_history.py --viscous --cells 32 64 128 --curvature height_fourth --right-angle-sidewalls
python scripts/verify_interfacial_mode_history.py --viscous --cells 32 64 128 --curvature height_fourth --right-angle-sidewalls --plic-gravity-potential
for reconstruction in youngs elvira; do
  python scripts/verify_interfacial_mode_history.py --viscous --cells 32 64 128 --curvature height_fourth --right-angle-sidewalls --plic-gravity-potential --geometric-stress "$reconstruction"
done
python -m pytest -q tests/test_height_function_curvature.py
```
