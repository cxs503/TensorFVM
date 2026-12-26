# Hysing momentum transport at a material interface

The opt-in `plic_mass` predictor transports the gas fraction first using the projected MAC velocity at the beginning of the step. Each phase supplies its own mass to the face flux. The staggered momentum volumes use the mean of the adjacent primal fluxes, the same sweep order as PLIC and the intermediate face masses. The pressure projection then uses the updated density. In the volume-weighted control the phase ordering and donor discretization are identical, while momentum uses the integrated volume flux. Each coupled calculation chooses its own stable step.

## Independent controls

A dense slab with unit transverse speed and a stationary light phase has a known translated momentum field. At density ratios 1, 10 and 1000, with Courant numbers ±0.25 and either translation axis, the coupled predictor reproduces the analytic local and integrated transverse momentum to the recorded precision. At ratio 1000 the component upwind control loses 4.683% of the integrated momentum. In a second test, compact alternating face data are transported diagonally and in a discretely divergence-free vortex. Across both sweep orders and both components the largest relative change in integrated momentum is 1.12 × 10⁻¹⁶. All four packets stay inside their initial extrema. The packet tests isolate transport from pressure and viscosity.

For two flat layers of equal half-cell thickness, constant shear traction requires a tangential velocity gradient inversely proportional to viscosity. The arithmetic vertex average yields a relative traction excess of (r − 1)²/(4r) for viscosity ratio r. At r = 100 the computed traction is 25.5025 times the analytic traction. The optional harmonic interior vertex viscosity reproduces the unit traction on both sides of the interface along either mesh axis. Tests cover ratios 1, 10 and 100, the zero-viscosity limit, dissipation, and the stable-step bound. The aligned-layer solution tests one interface orientation at a time. Curved and oblique interfaces also enter the bubble calculation.

## Coupled benchmark

The trajectory columns give maximum absolute errors over the published TP2D sample times. The last two columns refer to the state at 3 s. Gas area integrates the cell gas fraction below 0.8125 m, per unit depth. Reference areas from the digitized TP2D, FreeLIFE and MooNMD contours are 0.002086, 0.005311 and 0.002735 m². Their lowest contour points lie at 0.59379, 0.56222 and 0.65301 m. [Independent shape reference and endpoint gaps](artifacts/leg_hysing/hysing_shape_reference.json) · [Trajectory reference](artifacts/leg_hysing/hysing_trajectory_reference.json)

| Case 2 configuration | Cells per diameter | Centroid error (m) | Rise-speed error (m/s) | Lowest contour (m) | Gas below cut (m²) |
|---|---:|---:|---:|---:|---:|
| Component upwind | 16 | 0.02839 | 0.01680 | 0.76054 | 0.00347682 |
| Component upwind | 32 | 0.02327 | 0.01682 | 0.95120 | 4.0286e-15 |
| Dual volume control | 16 | 0.05362 | 0.02959 | 0.72240 | 0.00242364 |
| PLIC mass | 8 | 0.05207 | 0.04266 | 0.81891 | 0.0053948 |
| PLIC mass | 16 | 0.01488 | 0.02887 | 0.52392 | 0.0155617 |
| PLIC mass | 32 | 0.01107 | 0.02319 | 0.48467 | 0.00991196 |
| PLIC mass, full stress | 16 | 0.00635 | 0.01444 | 0.67136 | 0.00975587 |
| PLIC mass, full stress, harmonic viscosity | 16 | 0.00939 | 0.00774 | 0.71135 | 0.00748586 |

Both PLIC mass with component diffusion and PLIC mass with harmonic full stress passed the four paired SI and bubble-unit calculations to 3 s at 8 and 16 cells per diameter. Replaying the coupled face velocities through the same passive reconstruction reproduced the gas field at every sampled time for the component-diffusion runs. The published errors and inventories retain the differences between centroid, rise speed and skirt predictions. The benchmark evidence does not establish converged breakup or fragment sizes. [Per-run settings, reproduction commands and measurements](artifacts/leg_hysing/plic_mass_momentum.json) · [Baseline gas budget](artifacts/leg_hysing/skirt_gas_inventory.json)

## Oblique shear and refinement

The same constant-traction solution can be rotated in a square domain. The analytic stress tensor is constant in both fluids. For each internal velocity face the diagnostic multiplies the discrete stress divergence by the cell width and divides by the imposed shear traction. At viscosity ratio 100 on a 32 × 32 grid, with the interface through the box centre, the maximum imbalance at 15° is 11.376 for arithmetic viscosity and 1.850 for harmonic viscosity. At 30° the values are 6.418 and 1.702. The aligned harmonic result is below 3 × 10⁻¹⁵. The archive includes shifted interfaces and three resolutions. This residual gives an independent target for improving interfacial stress discretization. [Rotated shear measurements](artifacts/leg_hysing/oblique_shear.json)

At 32 cells per diameter the component-diffusion PLIC mass run reduces the maximum TP2D centroid discrepancy from 0.02327 to 0.01107 m. Its velocity discrepancy grows from 0.01682 to 0.02319 m/s. The simulated skirt has 0.009912 m² of gas below the cut, above all three independent estimates. The lowest point is 0.10912 m below TP2D. The new solver options remain opt-in while the full-stress refinement and oblique traction are assessed.

## When detached gas cores become visible

The count uses the orientation of each closed 0.5 contour to distinguish gas cores from liquid holes. It records every change between consecutive solver steps for two minimum enclosed areas, one cell and four cells. At 16 cells per diameter the cell area is 0.00097656 m². The two small reference contours at 3 s enclose about 1.07 cells each for TP2D and 2.39–2.57 cells for FreeLIFE on this mesh. MooNMD has a single digitized trace. The reference contours constrain the final state. They provide no independent breakup time.

With PLIC mass transport and component diffusion at 16 cells per diameter, the first change from one to three gas cores above four cell areas occurs between 2.09624 and 2.09824 s. All three remain above that threshold through 3 s. With harmonic full stress, three cores above one cell first appear between 2.60543 and 2.60645 s. Only the main core exceeds four cells through 3 s. At 8 cells per diameter, harmonic full stress retains a single core above one cell throughout. One cell there covers 0.00390625 m², larger than either detached reference contour of TP2D or FreeLIFE. [Step brackets, area thresholds and cut-region budgets](artifacts/leg_hysing/gas_core_transitions.json)

The contour comparison also measures total interface length, final circularity and sensitivity to the sampling of the independent contours. [Endpoint shape and Case 1 refinement](HYSING-CONTOUR-LENGTH.md)

The completed 32-cell full-stress calculation measures the gas fraction inside the trailing fragments, and the subcell shear study isolates the effect of reconstructing the vertex phase fraction. [Full-stress refinement and subcell shear](HYSING-VERTEX-SHEAR.md)
