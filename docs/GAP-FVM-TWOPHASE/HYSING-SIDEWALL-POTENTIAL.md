# Right-angle contact and gravitational potential at a two-fluid interface

The optional `TwoPhaseConfig.csf_right_angle_sidewalls=True` extends the volume fractions evenly across the closed vertical walls for balanced surface-tension curvature. This imposes a static 90-degree contact condition. Ghost cell centres are reflected about the wall face. Pressure and capillary gradients use the original MAC faces. All six curvature models reproduce the interior force of an explicitly mirrored domain in the regression, including on a mesh narrower than the smoothing stencil.

## Semicircular equilibrium on the left wall

Place the centre of the TP2D-sized gas disk on the wall and shift its vertical centre by one quarter cell. The semicircle has gas area 0.00052223 m² and the two-dimensional Young–Laplace pressure jump is 107.495 Pa. Release from exact equilibrium pressure with zero gravity for one quarter capillary time. The table uses five-column height curvature, including its narrow-stencil fallbacks.

| Cells across fragment diameter | Pressure jump error, original / reflected | Peak face speed, original / reflected (m/s) |
|---:|---:|---:|
| 2.33 | −42.64% / +25.03% | 0.00284 / 0.00333 |
| 4.67 | −22.77% / +13.34% | 0.02448 / 0.03084 |
| 9.34 | −12.28% / −0.61% | 0.04436 / 0.00158 |

The finer mesh resolves both the pressure jump and a lower spurious current with reflection. Reflection increases peak speed on the two coarser meshes. This test concerns a stationary right-angle contact. [Pressure jumps, both offsets, known-curvature controls and unit pairs](artifacts/leg_hysing/right_angle_sidewall_controls.json)

## Finite-time interface modes

For inverted Hysing Case 2 materials in the sealed 1 m box, the linear m = 8 mode has amplitude ratio 0.92772 at 0.15 s. The interface slope vanishes on both sidewalls. At 32, 64 and 128 cells the five-column results without explicit wall reflection are 0.93685, 0.94803 and 0.95552. With reflection they are 0.89715, 0.91800 and 0.92599. The original coarse result benefited from cancellation between the wall and interior errors. On the 128-cell grid reflection reduces the absolute amplitude-ratio error from 0.02780 to 0.00173. [Mode histories](artifacts/leg_hysing/right_angle_sidewall_controls.json) · [Original wall treatment and dispersion derivation](HYSING-INTERFACIAL-MODES.md)

## Matched density contrast and a known-interface force control

Vary the density ratio while keeping the sum of densities at 1001 kg/m³, the product of gravity and density jump at 979.02 N/m³, and the surface tension at 1.96 N/m. The equal layer depths make the analytical mode coefficient identical in every pair. With known curvature, changing the density ratio from 2 to 1000 on the 64-cell grid changes the transported-height acceleration from −9.586 to −7.484 s⁻² against −6.503 s⁻².

A second control evaluates the buoyancy jump at the known graph elevation Y. Transform pressure by adding ρgy to it. The gravitational source in this pressure variable is gY∇ρ. Translating back to the usual pressure, the extra force on an interior face is g(Y−y_face)Δρ/Δs, where Δρ is the density change between its adjacent cell averages. This control uses the analytical graph at release. At density ratio 1000 it gives −5.983, −6.305 and −6.419 s⁻² on 32, 64 and 128 cells, respectively. At ratio 2 the corresponding results are −5.929, −6.201 and −6.283 s⁻². This isolates the sensitivity to the location used to evaluate gravitational potential. [Matched-density measurements and analytical-graph results](artifacts/leg_hysing/matched_density_gravity_controls.json)

The solver can also estimate the interface elevation from reconstructed PLIC facets. [Reconstructed gravity, wave errors and coupled release](HYSING-PLIC-GRAVITY.md)

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_fragment_equilibrium.py --cpd 32 64 128 --periods .25 --curvature known divergence height_fourth --wall-drop
python scripts/verify_hysing_fragment_equilibrium.py --cpd 32 64 128 --periods .25 --curvature known divergence height_fourth --wall-drop --right-angle-sidewalls
python scripts/verify_interfacial_mode_history.py --right-angle-sidewalls
python scripts/verify_hysing_interfacial_mode.py --right-angle-sidewalls
for ratio in 2 10 100; do
  python scripts/verify_hysing_interfacial_mode.py --modes 6 8 --right-angle-sidewalls --matched-density-ratio "$ratio"
done
for ratio in 2 1000; do
  python scripts/verify_hysing_interfacial_mode.py --modes 6 8 --right-angle-sidewalls --matched-density-ratio "$ratio" --known-gravity-potential
done
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --curvature height_fourth --right-angle-sidewalls
```
