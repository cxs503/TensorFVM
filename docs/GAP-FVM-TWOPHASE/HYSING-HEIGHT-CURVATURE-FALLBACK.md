# Local curvature of resolved and under-resolved interfaces

Two opt-in balanced-force curvature estimators are available in the two-phase solver. `height_variational` differentiates the polygonal height-graph length. `height_parabola` uses the existing height-function estimate where the local volume fractions define a graph. Elsewhere it fits a quadratic to the positions and slopes of nearby reconstructed interface segments in local tangent coordinates. An ill-conditioned fit falls back to the existing normal fit. [Measurements and original reference file digests](artifacts/leg_hysing/local_height_curvature.json)

## Analytic ellipse

Integrate the change in analytic tangent angle over the part of each ellipse arc in a cell. Compare against numerical curvature times arc length using the sum of absolute cell errors divided by 2π. On the 32-cell grid, the 4:1 ellipse rotated 31° has a valid height graph on 75.94% of the perimeter. Cells outside this portion contribute 40.41 percentage points to the original 41.57% error. The quadratic fit reduces total error to 19.27%. With the major axis parallel to the grid the error falls from 61.18% to 23.34%. At 128 cells and 31° the error falls from 6.82% to 3.89%. For the 32-cell circle the error increases from 0.640% to 0.652%.

## Hysing Case 2

Initialize the exact disk, advance from rest to 2 s and compare transport methods from 2 to 3 s under the same material-momentum discretization. Each curvature choice uses its own adaptive steps. The area columns give the full-domain gas-fraction L1 error at 3 s in cm². The velocity column gives time-weighted RMS distance outside the published rise-speed range in mm/s.

| Curvature | Transport | TP2D | FreeLIFE | MooNMD | Velocity |
|---|---|---:|---:|---:|---:|
| Height/facet | PLIC | 204.01 | 237.71 | 166.47 | 6.21 |
| Variational | PLIC | 204.50 | 237.95 | 166.66 | 6.21 |
| Quadratic fallback | PLIC | 185.96 | 216.86 | 168.26 | 6.81 |
| Height/facet | Phase moments | 248.13 | 274.98 | 206.87 | 5.75 |
| Variational | Phase moments | 233.09 | 267.99 | 200.87 | 5.79 |
| Quadratic fallback | Phase moments | 220.76 | 269.48 | 168.80 | 6.59 |

The terminal shape and trajectory favor different closures on this 16-cells-per-diameter mesh. The results support independent resolution and capillary-equilibrium checks before selecting a production default.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_ellipse_facet_curvature.py --heights
for method in height_facet height_variational height_parabola; do
    python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature "$method" > "$method.json"
done
```

## Capillary oscillation

At 16 cells per diameter and initial log-axis stretch 0.04, native PLIC's normalized quadrupole RMS error over one analytic period is 0.1444 with height/facet, 0.1415 with variational height and 0.1410 with the quadratic fallback. Terminal kinetic energy divided by initial linear surface-energy excess is respectively 0.075, 0.070 and 0.086. With transported moments the variational and quadratic variants retain 48.71 and 20.07 times the initial excess. Improved terminal shape in Hysing is insufficient to establish dynamic energy accuracy. [Single-period samples and terminal energy](artifacts/leg_hysing/local_height_curvature.json)

## Smallest detached bubble

The original TP2D left satellite at 3 s encloses 0.00110508 m². Its area-equivalent disk has radius 18.755 mm and spans 1.20 cells on the 16-cells-per-parent-diameter grid. To test whether a round-droplet closure could represent this satellite, preserve the polygon area and fit only the disk centre to the cut-cell fractions. Compute a separate validation error with the withheld centred first moments. The control uses a 2,048-edge regular polygon integrated with the same polygon routine as the TP2D contour. The independently computed disk fractions and moments reproduce the control within 3×10⁻⁹ in the recorded normalized metrics.

| Parent cells per diameter | Satellite disk diameter (cells) | Fraction L1 error / satellite area across three grid offsets |
|---:|---:|---:|
| 16 | 1.20 | 13.75–27.30% |
| 32 | 2.40 | 24.96–27.30% |
| 64 | 4.80 | 28.71–28.91% |
| 128 | 9.60 | 29.29–29.50% |

These measurements rule out an area-only circular representation for the terminal TP2D satellite. Its actual outline and an equal-area round drop serve distinct validation purposes. [Fit residuals, held-out moments, source and SHA-256 digests](artifacts/leg_hysing/native_satellite_disk_fit.json)

The static control starts the equal-area circle at the analytic Laplace pressure. At one capillary time (0.05805 s), a quarter-cell shift gives signed jump errors of +9.49% with height/facet and −91.65% with quadratic fallback on the 16-cell parent grid. On the 32-cell parent grid the errors are +1.61% and +18.42%. The known-curvature control stays in equilibrium. This sensitivity motivates checking the available tangent support before accepting a quadratic fit. [Pressure, spurious speed, mass and fraction changes](artifacts/leg_hysing/native_satellite_coarse_pressure.json)

```sh
python scripts/verify_moment_drop_release.py --full-cycle --mode-energy --cpd 16 --box 4 --deformation .04 --models plic_height plic_variational moment_variational plic_parabola moment_parabola
python scripts/verify_hysing_satellite_disk_fit.py "$FEATFLOW"
python scripts/verify_hysing_fragment_equilibrium.py --native-directory "$FEATFLOW" --cpd 16 32 --curvature known height_facet component_facet height_parabola
```

## Bracketing a local fit

The optional `height_bracketed` closure accepts a quadratic when reconstructed segments extend at least half a minimum grid spacing on both sides of the evaluation facet along its tangent, with normals within 45° of its normal. A pure-phase rim enclosing the entire five-by-five stencil selects the existing normal fit. This avoids treating an unresolved closed drop as a single open arc. On the quarter-cell-shifted disk the pressure error falls from −91.65% to +9.49% at 16 cells per parent diameter and from +18.42% to +4.26% at 32. For the 4:1 ellipse rotated 31° on a 32-cell grid, the bracketed fit gives 29.29% instead of 19.27% for the unrestricted fit. [Static, ellipse, and original-contour measurements](artifacts/leg_hysing/bracketed_curvature.json)

Measure local signed turning on the actual TP2D left-satellite polygon at 3 s. Split every edge at grid faces to integrate its length in each cell. Compare minus numerical liquid-fraction curvature times that length with the polygon turn, first concentrated at the vertices and then spread uniformly on their adjacent half-edges. Both reference measures integrate to 2π. Their cellwise difference quantifies sensitivity to where the polygon turns are assigned.

| Parent cells per diameter | Centre offset (cells) | Height/facet | Quadratic | Bracketed | Reference difference |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.25 | 1.68 | 7.01 | 1.68 | 0.024 |
| 32 | 0.25 | 2.37 | 1.85 | 2.09 | 0.188 |
| 64 | 0.25 | 1.06 | 0.86 | 0.97 | 0.178 |
| 128 | 0.25 | 1.11 | 1.06 | 1.06 | 0.365 |

All errors in this table are sums of absolute cell turn differences in radians. The last three numerical columns before the reference difference use the distributed polygon turn. The fine-grid gap between methods is smaller than the variation between the two polygon measurements at this offset.

```sh
python scripts/verify_hysing_satellite_curvature.py "$FEATFLOW" --cpd 16 32 64 128
python scripts/verify_hysing_fragment_equilibrium.py --native-directory "$FEATFLOW" --curvature height_bracketed --cpd 16 32
python scripts/verify_ellipse_facet_curvature.py --heights --ratios 1 4
```

With bracketed fits and an integrated initial disk at 16 cells per diameter, native PLIC gives terminal full-field errors of 205.98, 225.09 and 150.08 cm² against TP2D, FreeLIFE and MooNMD. The moment branch gives 225.86, 268.42 and 166.97 cm². Their rise-speed RMS outside the reference range is 6.75 and 6.61 mm/s respectively. Bracketing improves local equilibrium on a shifted coarse drop, while the best full-field closure depends on the reference group.

The static-drop driver also accepts `--checkpoint-dir DIRECTORY`. It checkpoints each combination of grid, radius, subcell position, wall condition, duration and curvature independently. Restart restores the pressure warm start and maximum face speed over the completed steps. The shifted 32-cell regression interrupts the calculation after eight steps and compares the final report with an uninterrupted run.

At 64 cells per parent diameter the area-equivalent disk spans 4.80 cells. After one capillary time at quarter-cell offset, signed pressure-jump errors are +0.89% for height/facet, +0.54% for variational height, and +11.96% for both quadratic variants. The corresponding peak spurious speeds are 11.09, 9.76 and 9.67 mm/s. At zero offset the bracketed fit gives +15.18%. The coarse-grid pressure improvement from bracketing does not persist at this resolution. [Both offsets, fitted jumps and velocities](artifacts/leg_hysing/native_satellite_pressure_64.json)

## Refining the unrestricted quadratic fallback

Use the integrated initial disk, material momentum and identical `height_parabola` curvature on both branches. From 2 to 3 s the branches share 57 accepted steps at 16 cells per initial diameter and 119 at 32. All three full-field errors fall on refinement. At 32 cells native PLIC gives 83.13, 180.77 and 99.23 cm² against TP2D, FreeLIFE and MooNMD respectively. Phase moments give 129.58, 206.42 and 101.64 cm². The rise-speed RMS outside the published range decreases from 6.814 to 1.909 mm/s with native PLIC and from 6.588 to 0.828 mm/s with phase moments. At half gas fraction the left satellite area falls to 18.02% and 11.94% of the original TP2D area respectively. Repeat the paired-phase command above at `--cpd 32` for this refinement. [Reference digests, trajectories, terminal polygons and satellite measurements](artifacts/leg_hysing/quadratic_phase_refinement.json)

### Position and distribution of gas near the satellite

Measure all gas in the cell-aligned reference window extending two equivalent radii beyond the original TP2D left satellite. Integrate its centroid with the centred first moments in each cell. For native PLIC, reconstruct those moments from its terminal field. Separately normalize the numerical and original local fractions by their respective total masses and sum half the absolute differences. This total variation ranges from zero for distributions proportional in every cell to one for disjoint occupied cells. An empty window has no normalized distribution or centroid. Both grids enclose 11.05 cm² of reference gas.

| Cells per parent diameter | Transport | Local gas (cm²) | Centroid Δx (mm) | Centroid Δy (mm) | Total variation |
|---:|---|---:|---:|---:|---:|
| 16 | PLIC | 30.46 | −12.05 | +17.94 | 0.629 |
| 16 | Phase moments | 23.63 | −6.69 | +35.58 | 0.738 |
| 32 | PLIC | 6.47 | +16.01 | +5.94 | 0.928 |
| 32 | Phase moments | 8.57 | +3.14 | +10.97 | 0.576 |

The half-fraction threshold selects less satellite area on the refined moment branch than on the refined PLIC branch. Integrating all fractions shows that the moment branch retains more gas around the target and distributes that gas closer to the reference in total variation. Both branches still have a local deficit and a displaced centroid. [All margins, both satellites and source digests](artifacts/leg_hysing/quadratic_satellite_positions.json)

At 32 cells per initial diameter the exact-disk moment branch with variational height stays inside the published rise-speed range throughout the final second. Its TP2D full-field L1 is nevertheless 188.77 cm², compared with 169.27 cm² for height/facet and 129.58 cm² for the quadratic fallback. Against MooNMD the same three values are 151.63, 141.80 and 101.64 cm². Reproducing the inter-code rise-speed range alone would accept a closure with a larger geometric error against each of the three native polygons. [Matched 32-cell controls and trajectory measurements](artifacts/leg_hysing/height_phase_curvatures_32.json)

With the bracketed fit on the 32-cell grid, the native PLIC branch gives 82.96, 180.67 and 96.63 cm² against TP2D, FreeLIFE and MooNMD. Its speed RMS outside the reference range is 1.528 mm/s. For phase moments, bracketing increases all three contour errors relative to the unrestricted quadratic fit, from 129.58 to 138.82, 206.42 to 214.34 and 101.64 to 104.79 cm², while reducing speed RMS from 0.828 to 0.729 mm/s. Reproduce using the paired-phase feedback driver with `--cpd 32 --start 2 --exact-disc --material-momentum --paired-phase --phase-curvature height_bracketed`. [Matched measurements for all four curvature closures](artifacts/leg_hysing/height_phase_curvatures_32.json)

Using unrestricted quadratic curvature with donor-centroid transport at 8 cells per diameter changes the three moment-branch area errors from 701.36, 623.11 and 653.73 to 700.01, 619.32 and 654.95 cm². Speed RMS changes from 42.76 to 42.84 mm/s. Add `--donor-tangent --window-fluxes` to the 8-cell paired-phase quadratic run and repeat without `--donor-tangent`. [Matched window balances and trajectory measurements](artifacts/leg_hysing/quadratic_donor_transport.json)

At 16 cells, donor-centroid transport changes the same three errors from 220.76, 269.48, 168.80 to 216.56, 265.76, 165.90 cm². Speed RMS changes from 6.588 to 6.635 mm/s. [16-cell controls and flux balances](artifacts/leg_hysing/quadratic_donor_transport_16.json)

## Release of the deformed drop on the finer mesh

Repeat the quadratic-curvature full-cycle command above at 16 and 32 cells per drop diameter. The analytic small-deformation period is 0.160319 s. Two successive quadrupole zero crossings provide the measured period. At the analytic period, decompose the numerical kinetic energy into the resolved quadrupole mode and its residual. The table reports the residual divided by the initial linearized excess surface energy.

| Cells per diameter | Transport | Zero crossings | Measured period (s) | Quadrupole RMS | Terminal residual energy ratio |
|---:|---|---:|---:|---:|---:|
| 16 | PLIC | 2 | 0.169146 | 0.1410 | 0.0065 |
| 32 | PLIC | 2 | 0.164977 | 0.0825 | 0.0297 |
| 16 | Phase moments | 1 | unavailable | 0.6660 | 19.8714 |
| 32 | Phase moments | 1 | unavailable | 2.5018 | 31.5268 |

Refinement brings the PLIC period error down from 5.51% to 2.91%. The moment branch yields no second crossing within the observation window on either grid. Its large nonmodal kinetic energy persists despite relative gas-area drift below 3×10⁻¹⁵. This physical control limits the conclusions that can be drawn from a smaller Hysing contour error. [Crossings, time samples, energy decomposition and physical parameters](artifacts/leg_hysing/quadratic_drop_refinement.json)

## Donor-centroid transport at 32 cells per diameter

Repeat the 16-cell quadratic-curvature pair with `--cpd 32`. Both runs contain the same 119 accepted time steps from 2 to 3 s. Transporting the donor centroid reduces terminal gas-field area L1 from 129.58 to 127.62 cm² against TP2D, 206.42 to 205.86 cm² against FreeLIFE and 101.64 to 100.69 cm² against MooNMD. The RMS rise-speed distance outside the three-group envelope drops from 0.828 to 0.815 mm/s. The native PLIC control reproduces the same contour errors and speed in both runs. The improvement on the moment branch is below 2 cm² for each reference. [Terminal areas, rise-speed envelope and satellite windows](artifacts/leg_hysing/quadratic_donor_transport_32.json)

## Variational curvature in the independent drop-release control

At 32 cells per diameter the variational moment branch stays within the Hysing rise-speed envelope over the final second. To test the same closure under a known restoring force, release a slightly elliptical drop of radius 0.125 m in the four-diameter box, with initial logarithmic stretch 0.04. The linear quadrupole period is 0.160319 s. Twice the interval between consecutive signed deformation zero crossings gives the numerical period.

| Cells per diameter | Phase transport | Period error | Terminal nonmodal kinetic energy / initial excess surface energy |
|---:|---|---:|---:|
| 16 | Native PLIC | +4.03% | 0.0165 |
| 32 | Native PLIC | +2.84% | 0.0084 |
| 16 | Phase moments | −23.56% | 48.55 |
| 32 | Phase moments | −76.83% | 41.94 |

With phase moments the two crossings move closer together on refinement, and the remaining kinetic energy outside the quadrupole exceeds the initial excess surface energy by a factor of 41.94 on the finer grid. The native PLIC control resolves the period to 2.84% under the same curvature closure and grid. The moment branch still requires a capillary dynamics correction. [Physical inputs, crossings and sampled modal energy](artifacts/leg_hysing/variational_drop_refinement.json)

Run `python scripts/verify_moment_drop_release.py --full-cycle --mode-energy --cpd 16 32 --box 4 --deformation .04 --models plic_variational moment_variational`.

### Lower bound on energy creation

The closed box starts from rest with zero gravity, zero viscosity, equal phase densities and surface tension 1 N/m. The initial 4096-edge ellipse has surface energy 0.786341 J/m. At the end of one analytic period the variational moment branch has necessarily gained **at least 0.044966 J/m at 16 cells and 0.038589 J/m at 32 cells**. The 32-cell terminal kinetic energy alone is 0.039532 J/m. The initial excess above a circle of equal area is about 0.000943 J/m. For native PLIC the corresponding lower bounds are negative, so this test does not resolve an energy gain.

The bound uses the measured MAC kinetic energy and an independent lower bound on terminal gas perimeter. Place one cut inside each outermost strip of cells. Averaging across the width shows that each cut can be chosen to intersect gas along a length no greater than that strip's gas area divided by its width. The clipped region contains at least the gas area A in the interior cells. Its perimeter is at least 2√(πA), including any added cut segments. Subtract the four cut-length allowances to obtain a lower bound on the fluid-fluid perimeter without reconstructing a contour. At 32 cells those allowances sum to less than 10⁻¹³ m on both branches. This budget detects energy growth independently of how the velocity is projected onto the quadrupole. [Inputs and per-method terminal energy budgets](artifacts/leg_hysing/variational_drop_refinement.json)

### Source of the excess kinetic energy

The drop-release driver now records the capillary force and momentum-transport increment that the solver actually applied on every interior MAC face. Each impulse is dotted with the mean of the accepted starting and ending face velocities. The pressure contribution uses the gradient of the accepted total pressure. In the closed, equal-density, inviscid box these three terms sum to the kinetic-energy change. Across the following 16-cell runs the largest single-step closure error is below 1.3 × 10⁻¹⁷ J/m.

| Initial logarithmic stretch | Transport | Capillary work (J/m) | Momentum transport work (J/m) | Final kinetic energy (J/m) |
|---:|---|---:|---:|---:|
| 0.04 | Native PLIC | 0.000165 | −0.000098 | 0.000066 |
| 0.04 | Transported first moments | 0.220949 | −0.175040 | 0.045908 |
| 0, circular equilibrium | Native PLIC | 0.000015 | −0.000006 | 0.000010 |
| 0, circular equilibrium | Transported first moments | 0.220662 | −0.178573 | 0.042089 |

The resting circle has zero continuum velocity at all times. Removing the initial deformation leaves almost all of the positive capillary work on the transported-moment branch. Pressure contributes less than 3 × 10⁻¹⁵ J/m in magnitude and momentum transport dissipates energy in all four runs. In a separate half-stretch run (0.02), the 16-cell terminal energy creation lower bound is 0.041369 J/m, versus 0.044966 J/m at stretch 0.04.

To isolate the effect of retaining the donor first moments, the driver can reconstruct the gas moments from the current native PLIC cut before computing each coupled step's fluxes. Area and momentum still use the same swept face transfers. This control discards the previous first-moment geometry. At eight cells per diameter it reduces kinetic energy in the resting circle from 0.020745 to 0.000037 J/m. At 16 cells the reduction is from 0.042089 to 0.000015 J/m. For the 16-cell ellipse the period error changes from −23.56% to +4.04% and capillary work falls from 0.220949 to 0.000165 J/m. Run `python scripts/verify_moment_drop_release.py --full-cycle --mode-energy --step-work --cpd 8 16 --box 4 --deformation 0 .04 --models plic_variational moment_variational moment_reconstructed_variational`. [Accepted-step work sums, closure, shape histories and terminal bounds](artifacts/leg_hysing/drop_impulse_work.json)

Using the same box, material, curvature and observation period, change the donor reconstruction from Youngs to LVIRA with `--models moment_reconstructed_variational moment_lvira_variational`. At 16 cells per diameter the LVIRA circle finishes with 7.606 × 10⁻⁶ J/m of kinetic energy versus 1.522 × 10⁻⁵ J/m for Youngs. For the ellipse the period error changes from +4.04% to +3.95%, while the final kinetic energy increases from 6.695 × 10⁻⁵ to 7.143 × 10⁻⁵ J/m. The eight-cell LVIRA ellipse has too few measured zero crossings to estimate its period. [Shape samples and accepted-step budgets](artifacts/leg_hysing/drop_impulse_work.json)

For the contained quadratic donor at 16 cells per diameter, the initially resting circle ends one analytic period with 3.164 × 10⁻⁵ J/m of kinetic energy, versus 1.522 × 10⁻⁵ J/m for Youngs. On the deformed ellipse the measured period error is +3.97% versus +4.04%. Improving the ellipse period slightly increases the equilibrium-circle error. Reproduce with `--models moment_quadratic_variational moment_reconstructed_variational` and the full-cycle settings above. [Accepted step work and terminal energies](artifacts/leg_hysing/drop_impulse_work.json)

At eight cells per diameter a half-reconstructed donor reduces the resting circle's final kinetic energy from 0.020745 J/m (carried moments) to 0.007805 J/m. Full Youngs reconstruction produces 0.000037 J/m on the same equilibrium problem. For the ellipse, the half-weight donor gives a +15.58% period error versus +28.71% with carried moments. The fully reconstructed eight-cell ellipse has insufficient zero crossings for a period estimate. Use `--models moment_variational moment_half_reconstructed_variational moment_reconstructed_variational` with the full-cycle driver. [Shape, energy and impulse-work observations](artifacts/leg_hysing/drop_impulse_work.json)

The 32-cell LVIRA runs reach the analytic observation period of 0.16031873 s in 1,176 steps. The ellipse period error falls from +3.95% at 16 cells to +2.83% at 32 cells. The initially resting circle instead finishes with 2.262 × 10⁻⁵ J/m of kinetic energy, up from 7.606 × 10⁻⁶ J/m. The applied capillary work on that circle rises from 1.339 × 10⁻⁵ to 3.382 × 10⁻⁵ J/m. Convergence of the ellipse period and decay of parasitic currents therefore need separate checks. [Measured crossing times and accepted-step energy budgets](artifacts/leg_hysing/drop_impulse_work.json)

At 16 cells per diameter and 432 steps, the half-reconstructed resting circle ends with 0.045384 J/m of kinetic energy, compared with 0.042089 J/m for carried moments and 0.00001522 J/m for full Youngs reconstruction. The half-weight ellipse has only one measured quadrupole crossing in the analytic 0.160319 s observation window, so its period error is unresolved. Its terminal energy exceeds the initial capillary energy by at least 0.041627 J/m. [Energy ledgers and quadrupole observations](artifacts/leg_hysing/drop_impulse_work.json)

## Five curvature closures in Case 1 with paired unit systems

Hold the 1 × 2 m tank, initial 0.5 m diameter disk, arithmetic pressure links, default material velocity fit, conservative stress and harmonic vertex viscosity fixed. Integrate to 3 s with the full adaptive time step in SI and bubble units on 8 and 16 cells per initial diameter. At each last accepted time, compare the SI rise speed, circularity and centroid against the independently tabulated TP2D, FreeLIFE and MooNMD results. The maximum field error across the paired runs measures unit sensitivity.

Also test stationary circles and 4:1 ellipses rotated by 31° on 32² and 64² grids. Generate each fraction field by clipping a 4,096-vertex polygon; evaluate the independent curvature integral from the analytic tangent turning angle. The arc-length-weighted absolute curvature error is normalized by the total turn 2π. These static errors are independent of the Hysing trajectories.

| Closure | Cells/diameter | End (s) | Unit gate | Max fraction difference | Max velocity difference (m/s) | Rise speed minus TP2D / FreeLIFE / MooNMD (mm/s) |
|---|---:|---:|---|---:|---:|---:|
| height_parabola | 8 | 3.00000 | False | 4.288e-05 | 7.700e-05 | -2.732 / -3.038 / -2.738 |
| height_facet | 8 | 3.00000 | False | 7.035e-08 | 1.371e-07 | -4.722 / -5.027 / -4.727 |
| height_variational | 8 | 3.00000 | False | 1.317e-05 | 2.795e-04 | -4.362 / -4.667 / -4.367 |
| height_function | 8 | 3.00000 | False | 8.608e-05 | 5.163e-04 | +15.755 / +15.449 / +15.749 |
| divergence | 8 | 3.00000 | False | 3.868e-05 | 1.093e-04 | -2.355 / -2.660 / -2.360 |
| height_parabola | 16 | 3.00000 | False | 8.551e-07 | 3.718e-05 | +2.253 / +1.948 / +2.248 |
| height_facet | 16 | 3.00000 | False | 8.401e-07 | 3.862e-05 | +3.369 / +3.064 / +3.364 |
| height_variational | 16 | 3.00000 | False | 8.212e-07 | 2.949e-06 | +3.494 / +3.189 / +3.489 |
| height_function | 16 | 3.00000 | False | 1.842e-07 | 4.629e-07 | +5.914 / +5.609 / +5.909 |
| divergence | 16 | 3.00000 | False | 3.484e-08 | 6.767e-08 | +6.873 / +6.567 / +6.867 |

| Closure | Circle error at 32² / 64² (%) | Rotated 4:1 ellipse error at 32² / 64² (%) |
|---|---:|---:|
| height_parabola | 0.652 / 0.157 | 19.271 / 10.668 |
| height_facet | 0.640 / 0.160 | 41.571 / 17.624 |
| height_variational | 0.757 / 0.203 | 41.597 / 17.360 |
| height_function | 4.355 / 1.003 | 123.224 / 61.382 |
| divergence | 5.141 / 6.402 | 74.507 / 34.363 |

All ten trajectories reach 3 s. None meet every existing paired-unit threshold. For the 16-cell divergence run, the maximum velocity and pressure differences stay below their respective thresholds while the liquid-fraction difference exceeds 1e−8. The ellipse study assesses static interface accuracy and does not determine physical rise-speed accuracy.

[Ten paired trajectories and independent group values](artifacts/leg_hysing/three_second_case1_curvature_comparison.json) · [Analytic integrated-curvature errors](artifacts/leg_hysing/case1_curvature_ellipses.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_ellipse_facet_curvature.py --heights --baselines --cells 32 64 --ratios 1 4 --angles 31 > /tmp/ellipse-check.json
for n in 8 16; do for c in height_parabola height_facet height_variational height_function divergence; do
  python scripts/verify_hysing_time_refinement.py reference-ff/src/assets/files/bubble2 --cpd "$n" --time-step-factor 1 --curvature "$c" --check-against "$d/three_second_case1_curvature_comparison.json" > /dev/null || exit 1
done; done
```
