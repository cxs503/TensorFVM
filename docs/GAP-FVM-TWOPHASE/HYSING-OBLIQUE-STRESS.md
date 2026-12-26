# Oblique material interfaces in the full-stress predictor

Two viscous layers under unit tangential traction have an exact velocity parallel to their interface. The velocity gradient normal to the interface is the inverse material viscosity on each side. With interface unit normal (nₓ, nᵧ), the exact stresses are τₓₓ = −2nₓnᵧ, τᵧᵧ = 2nₓnᵧ and τₓᵧ = nₓ² − nᵧ² throughout both layers. The force divergence vanishes. The benchmark constructs the cell fractions from the half-plane and samples this continuous velocity on MAC faces.

The optional `plic_normal_viscosity` integrates liquid length on the two midlines joining opposite velocity faces. Each normal stress uses the corresponding harmonic material viscosity. At viscosity ratio 100, a 30° interface shifted a quarter of a cell on the 32 × 32 mesh gives normal-stress errors of 0.760 and 0.825 with cell-average viscosity. Using midline lengths and ELVIRA reduces each below 3 × 10⁻¹⁴. With Youngs normals the same geometric change gives 0.470 and 2.253, illustrating the sensitivity to reconstructed orientation.

## Shear at a vertex

The optional `planar_shear_viscosity` treats the two staggered shear differences together on square cells. Let a and b be the larger and smaller absolute normal components. In cell units the projected MAC segments have lengths a and b. The shear for this planar solution is a difference of two line averages of inverse viscosity, weighted by a² and b². Dividing by a² − b² gives a positive sampling measure. The central interval [−b/2, b/2] has mass b/(a+b). Each outer interval extending to ±a/2 has mass a/(2(a+b)). This form handles the diagonal limit without subtracting nearly equal squared lengths. Integrating the fitted plane against these weights gives the phase fraction used for harmonic shear viscosity. Adjacent mixed cells supply their fitted planes, weighted by α(1−α). Locally pure vertices use the surrounding cell average.

Both momentum components share the resulting shear stress. The same normal and vertex coefficients enter the explicit stability bound. Tests independently assemble the mixed-wall stress matrix to check symmetry, energy dissipation and stability. Centreline normal stresses also support rectangular cells. The planar shear option requires square cells.

With ELVIRA and both geometric options, the peak force imbalance times cell width is below 1.2 × 10⁻¹³ for viscosity ratio 100 across the archived 16, 32 and 64 grids, four orientations and two offsets. The coupled runs additionally sample curved, under-resolved interfaces for which a single local plane is an approximation.

## Hysing Case 2 at 16 cells per diameter

The table reports maximum discrepancies over the TP2D trajectory samples and gas area below 0.8125 m at 3 s. All runs use PLIC mass transport and full viscous stress. The area-based ELVIRA control already uses the reconstructed vertex dual area. TP2D, FreeLIFE and MooNMD give final skirt areas of 0.002086, 0.005311 and 0.002735 m².

| Reconstruction and stress | Centroid error (m) | Speed error (m/s) | Gas below cut (m²) |
|---|---:|---:|---:|
| Youngs, centreline normal stress | 0.00428 | 0.00894 | 0.006333 |
| Youngs, centreline and planar shear | 0.00516 | 0.00811 | 0.006192 |
| ELVIRA, area-based viscosity | 0.00672 | 0.01623 | 0.009327 |
| ELVIRA, centreline normal stress | 0.00434 | 0.00989 | 0.008592 |
| ELVIRA, centreline and planar shear | 0.00522 | 0.01041 | 0.009050 |

The unit-pair archive retains the pre-repair results. Roundoff slivers were initially extrapolated as fitted planes even when the PLIC plane constant had been pinned to a pure cell. A second failure selected opposite ELVIRA slopes on a reflection-symmetric unresolved tip after a change of units. The implementation excludes pinned slivers and averages slopes with numerically indistinguishable fit residuals. Regression tests exercise both cases. [Commands, unit comparisons, traction and trajectory data](artifacts/leg_hysing/oblique_interface_stress.json) · [Reference geometry sampled on the simulation grids](HYSING-SAMPLED-CONTOURS.md)

After the two repairs, each of the four ELVIRA SI and bubble-unit calculations reaches 3 s. The maximum speed conversion difference is 6.30 × 10⁻¹² m/s. The Youngs version of the same stress model also passes all four runs. The coupled 16-cell geometric shear result improves on the area-based ELVIRA centroid and speed errors, while the separate centreline-only variant gives smaller errors than the complete planar model at this resolution. All three ELVIRA cases leave more gas below the cut than any of the independent final contours. [Prescribed fragment controls](HYSING-FRAGMENT-TRANSPORT.md)
