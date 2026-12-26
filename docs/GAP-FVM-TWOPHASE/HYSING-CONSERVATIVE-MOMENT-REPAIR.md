# Enforcing feasible phase moments while preserving their block sum

For a fixed occupied area in a square cell, the possible two-component first moments form a convex set. A half-plane maximizes the moment in any chosen direction. The possible sum of moments in a block is also convex, with its support point obtained by summing the individual support points in the same direction. Inverting the direction on one octant establishes whether a requested sum is attainable and gives one feasible allocation. Cell areas stay fixed during this repair, so preserving the sum also preserves the block's physical phase centroid.

Start with the bounded-area, trapezoidal-source update on the frozen Case 2 MAC field. In a 2 × 2 block containing an infeasible cell, first attempt to repair only the infeasible cells. If needed, include the other cells. Unresolved blocks are reconsidered in successively larger dyadic blocks. The constructive allocation blends the radial projections of the original moments with a feasible block allocation when the block has sufficient slack. A second variant minimizes the sum of squared changes in the selected cells. It projects onto each cell's feasible set and solves for a shared two-component Lagrange multiplier. The implementation checks feasibility and closure and retains the constructive result if the numerical minimization cannot improve it. An impossible block is reported explicitly. [Initial balance and traced polygon reference](HYSING-FROZEN-MAC-MOMENT-STEP.md) · [All errors and repair budgets](artifacts/leg_hysing/conservative_moment_repair.json)

| Cells per diameter | Group | Infeasible cells before repair | Largest repair block (cells per side) | Cells changed by closest repair | Before repair moment increment L1 (m³) | Constructive (m³) | Closest (m³) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 64 | 16 | 146 | 1.927e-05 | 4.749e-05 | 2.135e-05 |
| 16 | FreeLIFE | 49 | 16 | 163 | 2.967e-05 | 4.312e-05 | 2.915e-05 |
| 16 | MooNMD | 56 | 16 | 179 | 2.477e-05 | 4.719e-05 | 2.43e-05 |
| 32 | TP2D | 127 | 32 | 323 | 2.688e-06 | 5.949e-06 | 2.674e-06 |
| 32 | FreeLIFE | 122 | 32 | 403 | 4.021e-06 | 6.989e-06 | 4.15e-06 |
| 32 | MooNMD | 140 | 32 | 345 | 2.949e-06 | 5.383e-06 | 3.145e-06 |
| 64 | TP2D | 232 | 32 | 554 | 3.062e-07 | 1.002e-06 | 5.893e-07 |
| 64 | FreeLIFE | 235 | 32 | 518 | 5.246e-07 | 1.125e-06 | 5.462e-07 |
| 64 | MooNMD | 289 | 32 | 634 | 4.507e-07 | 1.051e-06 | 5.168e-07 |

Every completed one-step row has zero remaining infeasible cells at the 1e-12 unit-cell moment threshold. The sum of each vector correction component is below 1e-13 m³. Feasibility can require changing several neighbouring cells. The error against the transported reference polygon can therefore increase, even when the closest repair minimizes the change from the original numerical update.

## Repeated moment transport at the same physical endpoint

Start once from native polygon areas and vector moments. Keep the MAC velocity fixed and divide the original trial duration into smaller steps. Rebuild signed face transfers from each new numerical state, apply the bounded-area update and repair the moments before the next step. Compare every run to the same independently traced polygons at the end of that duration. The last column is the largest cell moment magnitude excess during the run in unit-cell coordinates. The archive records roundoff-level area clipping separately.

| Cells per diameter | Group | Subcycles | End area L1 (cm²) | End moment L1 (m³) | Max moment excess |
|---:|---|---:|---:|---:|---:|
| 16 | TP2D | 1 | 5.5609 | 2.135e-05 | 8.67e-19 |
| 16 | TP2D | 2 | 2.8199 | 8.795e-06 | 6.94e-18 |
| 16 | TP2D | 4 | 1.8751 | 5.595e-06 | 7.29e-18 |
| 16 | FreeLIFE | 1 | 8.0684 | 2.915e-05 | 3.47e-18 |
| 16 | FreeLIFE | 2 | 5.3780 | 1.901e-05 | 6.94e-18 |
| 16 | FreeLIFE | 4 | 4.5726 | 1.594e-05 | 4.37e-16 |
| 16 | MooNMD | 1 | 9.4397 | 2.43e-05 | 0 |
| 16 | MooNMD | 2 | 6.6363 | 1.524e-05 | 6.94e-18 |
| 16 | MooNMD | 4 | 5.6638 | 1.172e-05 | 8.2e-17 |
| 32 | TP2D | 1 | 1.4644 | 2.674e-06 | 6.94e-18 |
| 32 | TP2D | 2 | 0.7358 | 1.702e-06 | 6.94e-18 |
| 32 | TP2D | 4 | 0.4959 | 8.671e-07 | 4.88e-16 |
| 32 | FreeLIFE | 1 | 2.6920 | 4.15e-06 | 6.94e-18 |
| 32 | FreeLIFE | 2 | 2.0753 | 2.741e-06 | 6.94e-18 |
| 32 | FreeLIFE | 4 | 1.8693 | 2.224e-06 | 7.06e-16 |
| 32 | MooNMD | 1 | 1.8844 | 3.145e-06 | 6.94e-18 |
| 32 | MooNMD | 2 | 1.2117 | 2.052e-06 | 2.4e-17 |
| 32 | MooNMD | 4 | 1.0176 | 1.284e-06 | 3.36e-16 |
| 64 | TP2D | 1 | 0.3563 | 5.893e-07 | 2.91e-17 |
| 64 | TP2D | 2 | 0.1948 | 1.899e-07 | 5.28e-16 |
| 64 | TP2D | 4 | 0.1274 | 1.546e-07 | 6.98e-16 |
| 64 | FreeLIFE | 1 | 0.7472 | 5.462e-07 | 2.95e-17 |
| 64 | FreeLIFE | 2 | 0.6117 | 3.963e-07 | 4.24e-16 |
| 64 | FreeLIFE | 4 | 0.5516 | 3.379e-07 | 6.15e-16 |
| 64 | MooNMD | 1 | 0.6195 | 5.168e-07 | 2.85e-17 |
| 64 | MooNMD | 2 | 0.4230 | 2.731e-07 | 4.74e-16 |
| 64 | MooNMD | 4 | 0.3353 | 1.963e-07 | 6.15e-16 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 16 32 64 --repair-moments
python scripts/verify_hysing_moment_step.py "$FEATFLOW" --cpd 16 32 64 --closest-repair
python scripts/verify_hysing_moment_subcycles.py "$FEATFLOW" --cpd 16 32 64 --subcycles 1 2 4
```

## Coupled phase substeps with shared momentum flux

The Hysing feedback driver can take several moment-transport substeps at frozen MAC velocity during one pressure and momentum step. Each substep reconstructs the current phase, limits its area flux and repairs its first moments. The momentum update uses the sum of the actual signed gas transfers on each face. Fixed-window storage diagnostics use the same sum. The native PLIC control keeps its usual phase step. The default is one substep.

For a prescribed rotation of the original left TP2D satellite at 32 cells per parent diameter, one, two and four normal-linear substeps give area L1 errors of 1.8235%, 1.6662% and 1.6034% of satellite area. At the same grid size in simple shear, the corresponding errors rise from 0.6504% to 0.6599% and 0.6646%. Each comparison uses the same physical endpoint within the flow and grid. The exact endpoint comes from the matrix exponential applied to the original polygon. [Prescribed motion at three resolutions, including signed centroid offsets and cellwise flux closure](artifacts/leg_hysing/affine_repaired_phase_subcycles.json)

The coupled Case 2 trials use a common warm state at 2 s, an integrated initial disc, material momentum, height/parabola curvature and the original three terminal contours at 3 s. The table gives the terminal area L1 in cm² and time RMS distance outside the rise-speed envelope in mm/s.

| Cells per diameter | Phase substeps | Coupled steps | TP2D | FreeLIFE | MooNMD | Speed |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 22 | 701.36 | 623.11 | 653.73 | 42.761 |
| 8 | 2 | 22 | 710.00 | 632.77 | 655.49 | 42.365 |
| 8 | 4 | 22 | 709.20 | 631.96 | 655.83 | 41.945 |
| 16 | 1 | 57 | 220.76 | 269.48 | 168.80 | 6.588 |
| 16 | 2 | 56 | 221.99 | 268.96 | 167.73 | 6.683 |
| 16 | 4 | 56 | 222.81 | 271.87 | 168.19 | 6.668 |
| 32 | 1 | 119 | 129.58 | 206.42 | 101.64 | 0.828 |
| 32 | 2 | 119 | 129.32 | 206.18 | 107.51 | 1.238 |
| 32 | 4 | 119 | 129.59 | 206.65 | 105.89 | 1.100 |

At 32 cells the three runs have identical time stamps throughout the 119 coupled steps. A second phase substep reduces TP2D and FreeLIFE contour errors by less than 0.3 cm² each, increases the MooNMD error by 5.87 cm² and increases the rise-speed RMS by 0.410 mm/s. Four substeps increase all three terminal contour errors relative to one substep, with the largest increase against MooNMD (4.25 cm²). Speed RMS increases from 0.828 to 1.100 mm/s. Gas area changes by less than 1.3 × 10⁻¹³ m² in all three runs. The one-substep default retains the lowest speed error at this resolution.

At 16 cells the speed RMS increases for both subcycled runs. Four substeps improve only the MooNMD contour error. At eight cells additional phase substeps slightly reduce the speed error while increasing the terminal contour error against each group. [Controls, flux balances and reference hashes](artifacts/leg_hysing/coupled_phase_subcycles.json)

```sh
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for steps in 1 2 4; do
    python scripts/verify_hysing_affine_moment_source.py "$FEATFLOW" --cpd 16 32 64 --subcycles "$steps"
    python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --phase-subcycles "$steps"
done
```

## Four-grid comparison immediately after the 2 s warm start

For Case 2, integrate the distance of the computed rise speed from the three published speed histories over the common interval [2.0, 2.1] s. Use linear interpolation at the two endpoints and split the integral at reference crossings. All runs use the native time step, exact initial disc, material momentum transport, height/parabola curvature and one phase substep. The 64-cell observations come from accepted coupled steps saved during the longer run.

| Cells per initial diameter | Moment transport speed RMS (mm/s) | Native PLIC speed RMS (mm/s) | Moment transport centroid height RMS (mm) |
|---:|---:|---:|---:|
| 8 | 31.301 | 31.559 | 8.822 |
| 16 | 15.529 | 15.307 | 0.000 |
| 32 | 0.659 | 0.256 | 0.320 |
| 64 | 1.567 | 0.900 | 0.000 |

At 64 cells the centroid stays within the reference envelope throughout the short interval. Rise-speed error increases from 32 to 64 cells for both phase schemes. Holding out TP2D, FreeLIFE and MooNMD in turn gives speed RMS distances of 2.105, 0.571 and 2.848 mm/s from the other two codes. Terminal contours require the complete 3 s solution. [Bracketing observations, source hashes and envelope integrals](artifacts/leg_hysing/early_window_four_grids.json)

Recompute from each complete run with `python scripts/compare_hysing_momentum_history.py RUN.json --reference-directory "$FEATFLOW" --trajectory-start 2 --trajectory-end 2.1`. For the archived early observations alone, pass each grid's observations and the three published history tables to `summarize_phase_trajectories` with the same start and end.

## Reconstructing donor geometry from the current volume fractions

In the Case 2 feedback driver `--compare-reconstructed-transport` adds a copy of the moment solver at the warm start. Before each momentum step this copy obtains centered gas moments from the native PLIC reconstruction of the current volume fractions. Both moment solvers use the same unsplit geometric transfer, limiter, moment repair, momentum scheme and curvature formula. All branches take the minimum stable time step together. The terminal contour L1 is measured in cm² against each group's original polygon; the rise-speed RMS outside the published envelope is in mm/s.

| Cells per diameter | Common steps, 2–3 s | Donor geometry | TP2D | FreeLIFE | MooNMD | Speed RMS |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 22 | Transported moments | 699.85 | 620.83 | 652.60 | 42.690 |
| 8 | 22 | Reconstructed moments | 643.76 | 593.74 | 575.53 | 40.394 |
| 16 | 57 | Transported moments | 220.04 | 268.76 | 170.32 | 6.577 |
| 16 | 57 | Reconstructed moments | 169.91 | 232.15 | 162.76 | 6.986 |
| 32 | 120 | Transported moments | 128.57 | 205.10 | 100.82 | 0.765 |
| 32 | 120 | Reconstructed moments | 92.17 | 183.58 | 96.66 | 2.081 |
| 32 | 120 | Native PLIC | 88.29 | 182.11 | 96.15 | 1.961 |

Reconstruction improves every terminal contour error on all three grids. At 16 cells its speed RMS increases by 0.409 mm/s. At 32 cells the mean of the three terminal errors falls from 144.83 to 124.14 cm² while the lower skirt contribution rises from 42.02 to 42.16 cm². The net contour improvement is above the skirt. The rise-speed RMS increases by 1.316 mm/s. At this resolution native PLIC has the smallest terminal contour error against each reference, while transported moments give the lowest speed RMS. Reproduce with `python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 16 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --compare-reconstructed-transport`. [Common times, shared controls, reference hashes and per-branch flux and error budgets](artifacts/leg_hysing/paired_reconstructed_transport.json)

## Fitting donor normals to neighbouring volume fractions

At 3 s, integrate each original Case 2 reference polygon on the Cartesian grid to obtain its cell fractions and centered gas first moments. Give only those fractions to the three PLIC normal estimators. The error below sums the Euclidean norm of the first-moment difference in each cell and multiplies by the cell width cubed. All methods see the same contour and fractions within each comparison.

| Cells per diameter | Reference | Youngs (10⁻⁶ m³) | ELVIRA (10⁻⁶ m³) | LVIRA (10⁻⁶ m³) |
|---:|---|---:|---:|---:|
| 32 | TP2D | 2.165 | 1.958 | 1.767 |
| 32 | FreeLIFE | 16.212 | 12.971 | 12.617 |
| 32 | MooNMD | 13.341 | 12.297 | 12.202 |
| 64 | TP2D | 0.283 | 0.201 | 0.217 |
| 64 | FreeLIFE | 2.281 | 1.702 | 1.664 |
| 64 | MooNMD | 2.350 | 2.490 | 2.490 |

At 32 cells, LVIRA reduces the cell moment error against Youngs for all three groups. At 64 cells the improvement persists for TP2D and FreeLIFE, while the MooNMD error grows by 6.0%. Reproduce the four-grid study with `python scripts/verify_hysing_donor_volume_fit.py "$FEATFLOW"`. [Reference file digests, integrated areas and all four grids](artifacts/leg_hysing/donor_volume_fit_geometry.json)

The coupled comparison adds `--donor-volume-fit lvira` to the 2–3 s feedback run above. Every branch shares the same accepted time steps. The contour errors use cm² and the rise-speed RMS outside the reference envelope uses mm/s.

| Cells per diameter | Steps | Donor reconstruction | TP2D | FreeLIFE | MooNMD | Speed RMS |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 22 | Youngs | 643.39 | 596.03 | 575.85 | 40.384 |
| 8 | 22 | LVIRA | 607.49 | 519.26 | 540.00 | 38.652 |
| 16 | 57 | Youngs | 172.90 | 228.36 | 159.53 | 6.982 |
| 16 | 57 | LVIRA | 184.45 | 251.88 | 158.91 | 6.504 |

On the coarsest grid, volume fitting improves all three terminal contour errors and the speed RMS. Native PLIC in the same run has a lower speed RMS of 38.005 mm/s. At 16 cells the fitted normal reduces speed RMS by 0.478 mm/s and slightly improves the MooNMD contour. The TP2D and FreeLIFE contour errors increase by 11.55 and 23.52 cm². [Common times, gas balance, trajectory errors and terminal contour errors](artifacts/leg_hysing/donor_volume_fit_feedback.json)

### Subcell area and a quadratic height donor

For the same polygon-derived cell fractions, intersect each PLIC gas half-plane with the original polygon. The symmetric difference is twice the gas area outside that intersection. At 32 cells per diameter, Youngs → LVIRA changes this difference from 4.86 → 4.40 cm² (TP2D), 35.04 → 27.48 cm² (FreeLIFE) and 26.47 → 24.88 cm² (MooNMD). These are errors in reconstructing the given terminal fractions. The coupled contour errors above also include the evolution of those fractions.

A second reconstruction uses the three adjacent column integrals of a single-valued interface to fit a quadratic height. It integrates the two centered first moments analytically when the graph lies wholly inside the donor cell. On folded profiles, near boundaries without a full stencil or where the graph crosses the top or bottom of the donor, it uses Youngs. The coupled transfer continues to use its existing geometric flux operator with these input moments.

| Cells per diameter | TP2D moment error change vs Youngs | FreeLIFE | MooNMD |
|---:|---:|---:|---:|
| 8 | +0.50% | +0.25% | +0.40% |
| 16 | −2.39% | −0.71% | −0.71% |
| 32 | −5.06% | −0.79% | −0.64% |
| 64 | −14.19% | −1.40% | −1.41% |

At 64 cells the quadratic fit applies to 150, 156 and 149 cells respectively. The local regression integrates an independently sampled quadratic in both coordinate directions and with either occupied side. Reproduce the polygon comparison with `python scripts/verify_hysing_donor_volume_fit.py "$FEATFLOW"` and the coupled comparison with `--donor-volume-fit height_quadratic`. [Moment errors, fit counts and geometric area differences](artifacts/leg_hysing/donor_volume_fit_geometry.json)

In the 8-cell coupled run from 2 to 3 s, Youngs and the quadratic donor take 22 common steps. The quadratic fit changes the three terminal contour errors by less than 0.03 cm² and the rise-speed RMS from 40.394 to 40.397 mm/s. At 16 cells, 57 shared steps give the same speed RMS to three decimals (6.986 mm/s). Youngs gives 169.82, 231.98 and 162.51 cm² against TP2D, FreeLIFE and MooNMD. The contained quadratic gives 169.82, 232.11 and 162.74 cm². The small static gain at this resolution does not improve the coupled trajectory. [Common times and per-branch errors](artifacts/leg_hysing/quadratic_height_feedback.json)

At 32 cells, all four transports reached 3 s in 120 common steps. The contained quadratic gives terminal area errors of 93.07, 184.39 and 95.96 cm², compared with 93.90, 184.68 and 96.27 cm² for Youngs. Native PLIC gives 88.29, 183.50 and 97.03 cm². Speed RMS is 2.073 mm/s for the quadratic, 2.075 mm/s for Youngs, 1.984 mm/s for native PLIC and 0.768 mm/s for transported moments. Thus the quadratic improves this reconstruction against all three contours on this grid, while the remaining FreeLIFE difference of 184.39 cm² is much larger than the 0.29 cm² improvement. [Four transports at 8, 16 and 32 cells](artifacts/leg_hysing/quadratic_height_feedback.json)

### Donor reconstruction at the start of the breakup window

Integrate the rise-speed distance from the three-code envelope over 2.0–2.1 s. Each grid uses its own adaptive time steps shared by all four branches. The 32-cell record covers the interval through its first accepted sample at or beyond 2.1 s. The speed values are RMS distances in mm/s.

| Cells per diameter | Native PLIC | Transported moments | Youngs moments | LVIRA moments |
|---:|---:|---:|---:|---:|
| 8 | 31.558 | 31.300 | 30.722 | 33.338 |
| 16 | 15.302 | 15.544 | 15.334 | 14.785 |
| 32 | 0.252 | 0.649 | 0.260 | 0.224 |

At 32 cells LVIRA also reduces the early centroid-height RMS from 0.395 to 0.384 mm relative to Youngs. The terminal contour comparison requires advancing to 3 s. Recompute from each volume-fit run with `python scripts/compare_hysing_momentum_history.py RUN.json --reference-directory "$FEATFLOW" --trajectory-start 2 --trajectory-end 2.1`. [Bracketing time samples, four observed trajectories and reference digests](artifacts/leg_hysing/donor_fit_early_window.json)

### Area-conserving quadratic donors crossing a cell face

The `height_clipped` donor also accepts a height graph that crosses a cell face. It splits the transverse interval at each intersection with the bottom or top of the cell, integrates the clipped height and its square on each piece, and shifts the graph to match the input gas fraction. Each accepted curved fit therefore has the donor's prescribed area. The transfer uses the fitted moments. Independent strip integration checks horizontal, vertical and reflected donors, including curves crossing a face twice.

| Cells per diameter | TP2D moment error change vs Youngs | FreeLIFE | MooNMD |
|---:|---:|---:|---:|
| 8 | −0.77% | −0.33% | −0.74% |
| 16 | −6.06% | −1.47% | −2.00% |
| 32 | −12.76% | −1.77% | −1.81% |
| 64 | −31.52% | −3.55% | −3.24% |

Allowing face crossings raises the number of fitted TP2D cells from 150 to 248 on the 64-cell grid. All twelve static comparisons improve over Youngs. Reproduce the feedback case with `--donor-volume-fit height_clipped`. [Integrated polygon moments and fit counts](artifacts/leg_hysing/donor_volume_fit_geometry.json)

At 8 cells per diameter, the clipped donor takes the same 22 coupled steps as Youngs over 2–3 s. Terminal TP2D, FreeLIFE and MooNMD contour errors increase by 0.79, 0.99 and 0.77 cm². Rise-speed RMS increases from 40.394 to 40.437 mm/s. At 16 cells, Youngs and the clipped donor take 57 common steps. TP2D, FreeLIFE and MooNMD contour errors change from 170.15, 232.63 and 163.06 cm² to 169.85, 232.12 and 162.58 cm² respectively. Both speed RMS values round to 6.986 mm/s. The improved static moment fit alone does not close the dynamical gap. [Coupled histories and error budgets](artifacts/leg_hysing/clipped_height_feedback.json)

### Coupled time-step sensitivity on a fixed grid

The `--feedback-dt-factor` switch scales the common stable time step of all coupled branches after the warm start. It also refines the momentum and pressure updates. The 8-cell runs use the same 2 s state, reference digests, curvature and phase subcycling. Each reaches 3 s. A factor of 1 takes 22 steps and 0.5 takes 44. A factor of 0.25 takes 87.

| Donor | Factor | TP2D contour (cm²) | FreeLIFE (cm²) | MooNMD (cm²) | Speed RMS (mm/s) |
|---|---:|---:|---:|---:|---:|
| Native PLIC | 1 | 631.23 | 573.31 | 550.71 | 38.037 |
| Native PLIC | 0.5 | 671.60 | 594.53 | 593.69 | 40.057 |
| Native PLIC | 0.25 | 675.32 | 590.52 | 598.96 | 40.998 |
| Transported moments | 1 | 699.85 | 620.83 | 652.60 | 42.690 |
| Transported moments | 0.5 | 717.05 | 639.81 | 663.90 | 43.638 |
| Transported moments | 0.25 | 720.29 | 643.05 | 673.95 | 44.021 |
| Youngs moments | 1 | 643.76 | 593.74 | 575.53 | 40.394 |
| Youngs moments | 0.5 | 644.63 | 591.88 | 566.08 | 40.997 |
| Youngs moments | 0.25 | 677.46 | 591.65 | 604.22 | 41.412 |

Halving the step on this coarse grid increases native PLIC's TP2D contour error by 40.37 cm². Youngs moments have a much smaller change against TP2D and improve against MooNMD by 9.45 cm². All three rise-speed RMS errors increase. At a quarter step the Youngs TP2D and MooNMD errors grow relative to the half step by 32.83 and 38.14 cm². The half-step improvement against MooNMD does not persist. Reproduce the paired runs with `--compare-reconstructed-transport --feedback-dt-factor 1` and `--compare-reconstructed-transport --feedback-dt-factor 0.5` using the same warm-start options. Run `python scripts/compare_hysing_feedback_steps.py RUN1.json RUN2.json` to check controls, initial observations, accepted times and error budgets. [Three time-step factors at eight cells](artifacts/leg_hysing/feedback_dt_8.json)


The RMS difference between two numerical trajectories is integrated over the union of their accepted times. At eight cells per diameter the rise-speed difference between full and half steps is 2.905 mm/s for native PLIC, 2.125 mm/s for transported moments and 2.182 mm/s for Youngs moments. From half to quarter steps the corresponding differences fall to 1.800, 1.122 and 0.999 mm/s. The quarter-step speed errors relative to the independent envelope remain 40.998, 44.021 and 41.412 mm/s. Time refinement reduces the variation between these computed speed histories while leaving a much larger discrepancy with the published rise speed. [Piecewise-linear speed, centroid and circularity integrals](artifacts/leg_hysing/feedback_dt_8.json)

At 16 cells per diameter, halving the stable step takes 114 steps from the same warm state (57 at full step). Native PLIC, transported moments and Youngs moments give rise-speed RMS changes of 6.792 → 6.663, 6.577 → 6.558 and 6.986 → 6.794 mm/s respectively. Youngs terminal contour errors change by −0.90, +3.38 and +6.38 cm² against TP2D, FreeLIFE and MooNMD. The time-step effect on speed changes sign between eight and sixteen cells per diameter. [Matched controls and 16-cell temporal differences](artifacts/leg_hysing/feedback_dt_16.json)

### Partial donor reconstruction

A carried moment and a moment reconstructed from the same fraction describe equal gas areas. The option `--reconstruction-weight 0.5` takes their arithmetic mean in each cell before the unsplit transfer. The gas fraction, pressure update, face ledger and curvature formula are shared with the control branches. The common step is the minimum stable step across all branches. The test checks the actual output fraction, both face transfers and accepted first moment for partial weights.

| Cells per diameter | Donor | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) | Speed RMS (mm/s) |
|---:|---|---:|---:|---:|---:|
| 8 | Carried | 700.68 | 622.32 | 654.16 | 42.690 |
| 8 | Half reconstructed | 620.19 | 542.79 | 572.28 | 40.807 |
| 8 | Fully reconstructed | 643.81 | 594.06 | 575.61 | 40.399 |
| 16 | Carried | 220.04 | 268.76 | 170.32 | 6.577 |
| 16 | Half reconstructed | 183.35 | 254.39 | 179.04 | 6.976 |
| 16 | Fully reconstructed | 169.91 | 232.15 | 162.76 | 6.986 |

On these 22 shared steps, partial reconstruction produces the smallest error of the three moment treatments against all three terminal reference contours. The fully reconstructed donor gives a lower rise-speed RMS than the half-weight donor at eight cells. At 16 cells the half-weight branch has larger terminal errors than full reconstruction against every reference and its speed RMS improves by only 0.010 mm/s. [Common times, gas drift and reference comparisons](artifacts/leg_hysing/blended_donor_feedback.json)

At 32 cells the four branches reach 3 s in 120 common steps. The half-weight donor gives terminal errors of 98.22, 191.71 and 102.34 cm², compared with 92.17, 183.58 and 96.66 cm² for full reconstruction. Its speed RMS outside the independent envelope falls from 2.081 to 1.906 mm/s. Carried moments alone give 0.765 mm/s. Partial reconstruction improves the coarse-grid contours at eight cells, but increases all three errors against full reconstruction at both 16 and 32 cells. [Three-grid results with shared time steps](artifacts/leg_hysing/blended_donor_feedback.json)

### Separating height and shape at 32 cells per diameter

As a diagnostic at 3 s, translate each published polygon vertically by the difference between its integrated centroid and the numerical centroid. Use the numerical gas first moments in the centroid calculation. The translation keeps every vertex inside the tank and preserves the reference area. Integrate the shifted polygon again on the original grid before computing cell-fraction L1. The shift is fixed by the centroid, without fitting the L1 error. The absolute-position errors remain the benchmark observations.

| Donor | Reference | Vertical shift (mm) | Absolute-position error (cm²) | Height-aligned error (cm²) |
|---|---|---:|---:|---:|
| Native PLIC | TP2D | +4.90 | 88.29 | 76.18 |
| Native PLIC | FreeLIFE | +17.34 | 182.11 | 243.64 |
| Native PLIC | MooNMD | +4.47 | 96.15 | 103.35 |
| Carried moments | TP2D | +3.12 | 128.57 | 92.45 |
| Carried moments | FreeLIFE | +15.56 | 205.10 | 190.69 |
| Carried moments | MooNMD | +2.68 | 100.82 | 84.65 |
| Youngs moments | TP2D | +5.32 | 92.17 | 82.74 |
| Youngs moments | FreeLIFE | +17.76 | 183.58 | 245.96 |
| Youngs moments | MooNMD | +4.89 | 96.66 | 109.25 |

With Youngs donors, matching the FreeLIFE centroid raises the contour error by 62.38 cm². Bulk height correction alone cannot reconcile those outlines. Carried moments give a closer height-aligned shape against FreeLIFE and MooNMD, although their error at the original position was larger. Reproduce with `python scripts/verify_hysing_height_alignment.py "$FEATFLOW" RUN.json COUPLED_CHECKPOINT.pt`. The comparison verifies the original source digests, terminal observations and unshifted contour errors. [Full state comparisons and integrated reference areas](artifacts/leg_hysing/height_aligned_contours_32.json)

### Donor relaxation in physical time

A fixed reconstruction weight is applied once per coupled step. To keep the relaxation rate fixed when changing step size, use `--donor-relaxation-time-s TAU`. For an accepted step of duration Δt the reconstructed fraction of the donor moment is 1 − exp(−Δt/τ). For a frozen target, subdividing the time interval gives exactly the same final moment. A regression checks that result through the geometric phase transport with zero advection. The choice τ = 0.025 s serves as a sensitivity control.

At eight cells per diameter, the 22 accepted steps from 2 to 3 s give weights between 0.757 and 0.871. The resulting TP2D, FreeLIFE and MooNMD errors are 625.31, 572.99 and 586.14 cm², compared with 643.76, 593.74 and 575.53 cm² for full reconstruction on the same steps. The rise-speed RMS increases from 40.394 to 41.782 mm/s. [Accepted times, reference errors and flux budgets](artifacts/leg_hysing/relaxed_donor_feedback.json)

Halving the time step at the same 0.025 s relaxation time gives 44 accepted steps. The terminal area errors against TP2D, FreeLIFE and MooNMD become 624.10, 568.66 and 572.15 cm². The rise-speed trajectories differ by 1.176 mm/s RMS between the two time steps, while the half-step trajectory still misses the independent speed envelope by 41.050 mm/s RMS. At this resolution, time refinement alone leaves a much larger discrepancy against the independent solvers. [Matched controls, accepted times and all four trajectory comparisons](artifacts/leg_hysing/relaxation_dt_8.json)

At 16 cells per diameter and 57 common steps the same physical relaxation gives terminal errors of 183.58, 254.36 and 180.72 cm². Full Youngs reconstruction on those steps yields 169.91, 232.15 and 162.76 cm². Relaxation lowers speed RMS from 6.986 to 6.935 mm/s while increasing all three contour errors. [Per-grid flux and reference comparisons](artifacts/leg_hysing/relaxed_donor_feedback.json)

At quarter step on the 16-cell grid the solver takes 231 accepted steps. From half to quarter step the rise-speed trajectories differ by 0.999 mm/s RMS for native PLIC, 0.210 mm/s for carried moments and 0.420 mm/s for reconstructed Youngs moments. Their RMS distances outside the independent envelope remain 6.668, 6.511 and 6.680 mm/s. For Youngs donors the terminal area error against all three contours increases on this last refinement, to 171.93, 239.49 and 171.54 cm². [Three step sizes and exact trajectory comparisons](artifacts/leg_hysing/feedback_dt_16.json)

### Four-grid breakup window through 3 s

The 64-cell run reached 3 s after 322 coupled steps from the 2 s warm state. Each pair below used the same accepted times on its own grid. Rise-speed and height errors are RMS distances outside the envelope of the three independent histories, integrated in physical time over 2–3 s. The three area columns are terminal contour L1 differences on the indicated grid in cm².

| Cells per diameter | Gas transport | Speed (mm/s) | Height (mm) | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Native PLIC | 37.908 | 24.159 | 629.33 | 567.60 | 554.04 |
| 16 | Native PLIC | 6.814 | 0.000 | 185.96 | 216.86 | 168.26 |
| 32 | Native PLIC | 1.909 | 2.279 | 83.13 | 180.77 | 99.23 |
| 64 | Native PLIC | 0.829 | 0.697 | 56.80 | 156.04 | 107.97 |
| 8 | Carried moments | 42.761 | 29.416 | 701.36 | 623.11 | 653.73 |
| 16 | Carried moments | 6.588 | 0.000 | 220.76 | 269.48 | 168.80 |
| 32 | Carried moments | 0.828 | 1.449 | 129.58 | 206.42 | 101.64 |
| 64 | Carried moments | 0.854 | 0.332 | 67.36 | 164.39 | 89.46 |

Holding TP2D, FreeLIFE and MooNMD out in turn gives speed RMS distances of 2.818, 5.582 and 0.901 mm/s against the two remaining solvers. The 32-to-64 speed trajectories differ by 1.301 mm/s for native PLIC and 1.004 mm/s for carried moments. All three carried-moment terminal contour errors fall on this refinement. For native PLIC the MooNMD error rises by 8.74 cm². FreeLIFE gives the largest terminal discrepancy for both schemes at 64 cells. Gas area changes over the 64-cell window are +7.10 × 10⁻¹⁵ and −8.38 × 10⁻¹⁴ m² respectively. [Source hashes, full envelope and contour comparisons, and differences between grids](artifacts/leg_hysing/terminal_window_four_grids.json)

On the 64-cell grid the three native contours impose a 75.67 cm² lower bound on the mean cell-area L1 error. Native PLIC and carried moments give nearly identical means of 106.94 and 107.07 cm². In the skirt below 0.8125 m, the cell averages bound the common FreeLIFE gas area from above at 0.48 cm² for native PLIC and 7.89 cm² for carried moments. Above and below the skirt together, carrying moments still increases the FreeLIFE error from 156.04 to 164.39 cm². This identifies a tradeoff between lower-skirt capture and whole-bubble shape.

Shifting the FreeLIFE reference vertically to the numerical centroid increases its 64-cell error from 156.04 to 257.44 cm² for native PLIC, and from 164.39 to 223.11 cm² for carried moments. The shifts are +14.65 and +13.98 mm. As at 32 cells, adjusting the bulk rise height cannot explain the shape discrepancy. [Direct and height-matched contour comparisons](artifacts/leg_hysing/height_aligned_contours_64.json)

Splitting the area error by horizontal row isolates the effect of lateral placement. Sum the absolute net gas-area discrepancy in each row. The remaining L1 error equals twice the smaller of excess and missing gas within each row. For native PLIC against FreeLIFE, the two terms are 140.81 and 15.23 cm². Matching the centroid raises the row-area term to 251.90 cm² while lowering the lateral term to 5.54 cm². For carried moments the same terms change from 132.24 and 32.15 to 198.20 and 24.91 cm². The main discrepancy therefore lies in the distribution of gas area over height.

Intersecting the actual Youngs half-planes with the digitized polygons removes within-cell cancellation from the comparison. The native PLIC symmetric differences at 64 cells are 57.31, 156.99 and 108.75 cm² against TP2D, FreeLIFE and MooNMD. Applying the same Youngs observation to the carried-moment fractions gives 68.29, 168.91 and 92.24 cm². The FreeLIFE common skirt areas are 0.198 and 6.386 cm² respectively. [Horizontal row budgets and integrated subcell intersections](artifacts/leg_hysing/height_aligned_contours_64.json)

At the same 0.025 s relaxation time on the 16-cell grid, halving the time step increases the TP2D, FreeLIFE and MooNMD errors from 183.58, 254.36 and 180.72 to 194.59, 267.37 and 190.40 cm². Speed RMS outside the reference envelope falls from 6.935 to 6.846 mm/s. The two numerical speed histories differ by 1.111 mm/s RMS. Applying the relaxation in physical time therefore still leaves sensitivity to the coupled flow and phase time step. [Matched controls and errors](artifacts/leg_hysing/relaxation_dt_16.json)

### LVIRA donor fitting at 32 cells per diameter

On 120 matched steps from 2 to 3 s, replacing Youngs donor reconstruction with LVIRA reduces the TP2D and FreeLIFE terminal area errors from 86.84 to 78.93 and from 181.11 to 180.60 cm². The MooNMD error increases from 96.41 to 98.49 cm². Speed RMS outside the independent envelope increases from 2.095 to 2.748 mm/s. Thus the improved static cell-moment fits at this resolution give mixed results once coupled to the moving phase and momentum. [Common time steps, contour comparisons and speed envelope](artifacts/leg_hysing/donor_volume_fit_feedback.json)

### Four-grid Youngs donor test over 2.0–2.1 s

| Cells per diameter | Native PLIC | Carried moments | Reconstructed Youngs moments |
|---:|---:|---:|---:|
| 8 | 31.558 | 31.300 | 30.722 |
| 16 | 15.305 | 15.527 | 15.361 |
| 32 | 0.252 | 0.649 | 0.260 |
| 64 | 0.900 | 1.567 | 0.870 |

Entries are rise-speed RMS distances in mm/s from the envelope of the three published trajectories. At 64 cells reconstructing donor moments reduces this early speed error by 0.697 mm/s relative to carrying them. All three centroid heights remain inside the published envelope during this interval. From 32 to 64 cells the speed error increases with all three transports. These measurements cover the first tenth of a second after the common warm start. The 64-cell Youngs terminal contour requires the full 3 s result.

Reproduce the runs with `verify_hysing_moment_feedback.py` using `--start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --compare-reconstructed-transport`. Run `python scripts/compare_hysing_momentum_history.py RUN.json --reference-directory "$FEATFLOW" --trajectory-start 2 --trajectory-end 2.1`. The stored samples include the first step bracketing 2.1 s and the reference checksums used to identify each run. [Bracketing samples, reference holdouts and integrated errors](artifacts/leg_hysing/early_reconstructed_four_grids.json)

### Direction of the rise-speed error during 2.0–2.5 s

The trajectory diagnostic integrates squared distances below and above the
three-code envelope separately. Both RMS values use the full 0.5 s
denominator; their squares sum to the squared outside-envelope RMS.
Each grid's two time-step factors start with identical bubble observations.
The integration splits at the endpoints and all crossings of the interpolated
curves. All values below refer to native PLIC and are in mm/s.

| Cells per diameter | Step factor | Below RMS | Above RMS | Time inside envelope |
|---:|---:|---:|---:|---:|
| 8 | 1 | 40.691 | 0 | 0.00% |
| 8 | 0.5 | 41.581 | 0 | 0.00% |
| 16 | 1 | 9.514 | 0 | 22.76% |
| 16 | 0.5 | 9.419 | 0 | 19.62% |
| 32 | 1 | 0.113 | 0.280 | 75.64% |
| 32 | 0.5 | 0.123 | 0.252 | 79.50% |

Both coarse grids underpredict the speed whenever it leaves the reference
range. At 32 cells all three transport branches cross both sides. Halving
the step raises the above-envelope RMS for carried moments from 0.334 to
0.446 mm/s while reducing it for native PLIC. A uniform increase in buoyant
acceleration based only on the coarse-grid deficit would therefore have
the wrong sign over part of this interval on the finer grid.

Use the feedback reproduction command above with 8, 16 and 32 cells and
`--feedback-dt-factor 1` or `0.5`. Re-integrate the saved observations with
`scripts/compare_hysing_momentum_history.py RUN --reference-directory REF --trajectory-start 2 --trajectory-end 2.5`.
[Accepted samples, source hashes, per-branch directional RMS and duration fractions](artifacts/leg_hysing/directional_feedback_to_2p5s.json)

### Spatial sensitivity during 2.1–2.2 s

The two finest grids can both lie near the published speed range while
still producing distinguishable trajectories. On the 64-cell grid the
rise-speed RMS outside the TP2D, FreeLIFE and MooNMD envelope is 0.080,
0.203 and 0.062 mm/s for native PLIC, carried moments and reconstructed
Youngs moments, respectively. All three 64-cell centroid heights remain
inside the reference envelope throughout this interval.

| Grid pair (cells per diameter) | Native PLIC | Carried moments | Reconstructed moments |
|---|---:|---:|---:|
| 8 and 16 | 26.884 | 27.383 | 26.896 |
| 16 and 32 | 15.152 | 13.393 | 15.766 |
| 32 and 64 | 0.223 | 0.746 | 0.343 |

Entries are RMS rise-speed differences between adjacent numerical grids in
mm/s. The 32-to-64 centroid-height differences are 1.641, 1.536 and
1.678 mm. Each simulation uses its own accepted time grid and mesh-specific
warm state. The postprocessor clips to the common interval and integrates
piecewise-linear differences on both sets of knots. These figures quantify
refinement sensitivity over 0.1 s. They give no order estimate for a final
breakup contour. Run `scripts/compare_hysing_spatial_trajectories.py` on the
archived grid observations to reproduce the comparison.
[Physical observations and reference-envelope errors](artifacts/leg_hysing/reconstructed_grids_2p1_to_2p2.json) ·
[Successive-grid errors for all four observables](artifacts/leg_hysing/spatial_differences_2p1_to_2p2.json)

### Full breakup window at 32 cells per diameter under time refinement

For the 2–3 s window, the nominal and half-step runs take 120 and 236
steps from matching warm-start observations. Halving the step decreases
the rise-speed envelope RMS from 1.961 to 1.645 mm/s for native PLIC
and from 2.081 to 1.776 mm/s for reconstructed Youngs moments. For
carried moments it increases from 0.765 to 1.047 mm/s. The RMS speed
differences are 0.389 mm/s for native PLIC, 0.456 mm/s for reconstructed
Youngs moments and 0.448 mm/s for carried moments. All nine terminal area errors against the three published
contours increase. For carried moments the increases are 4.20, 6.06 and
5.01 cm². Temporal refinement changes which observable improves.

A third run took 466 accepted steps at one quarter of the nominal stable
step. In the table, the speed error is RMS distance outside the three-group
reference envelope over 2–3 s. The next column integrates the difference
between the half- and quarter-step numerical speed histories. The last three
columns give quarter-step minus half-step terminal area errors.

| Transport | Quarter-step speed error (mm/s) | Successive speed RMS (mm/s) | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) |
|---|---:|---:|---:|---:|---:|
| Native PLIC | 1.570 | 0.231 | +1.932 | +3.177 | −0.250 |
| Carried moments | 0.720 | 0.409 | +1.641 | +2.788 | −1.655 |
| Reconstructed Youngs moments | 1.566 | 0.355 | +1.018 | +2.388 | +1.257 |

All three successive speed differences decrease on this refinement, and all
three quarter-step speed histories are closer to the envelope than their
half-step counterparts. Seven of nine terminal contour errors increase.
The carried-moment speed error is nonmonotone across the three step sizes.
These observations quantify time-step sensitivity at a fixed grid.

To reproduce, set REF to the pinned FEATFLOW Case 2 data directory and run

```sh
for F in 1 0.5 0.25; do
  PYTHONPATH=src:scripts python scripts/verify_hysing_moment_feedback.py "$REF" \
    --cpd 32 --start 2 --paired-phase --material-momentum --exact-disc \
    --phase-curvature height_parabola --window-fluxes --compare-reconstructed-transport \
    --feedback-dt-factor "$F" > "step-$F.json"
done
PYTHONPATH=src:scripts python scripts/compare_hysing_feedback_steps.py step-1.json step-0.5.json step-0.25.json
```

[Step settings, reference hashes, and per-method errors](artifacts/leg_hysing/feedback_dt_32.json)

Decomposing the change in mean terminal area error identifies different
causes for the three transport methods. Values are half-step minus
nominal-step errors in cm². The fixed-total-area reference floor changes
by less than 0.001 cm² in each comparison.

| Transport | Row inventory | Horizontal placement within rows | Mean contour error |
|---|---:|---:|---:|
| Native PLIC | +0.53 | +2.07 | +2.60 |
| Carried moments | +6.64 | −1.55 | +5.09 |
| Reconstructed moments | −4.86 | +5.55 | +0.68 |

The small net change for reconstructed moments masks two larger opposing
changes. Their signs distinguish a horizontal placement error from a
wrong amount of gas at each height. The archived comparator retains the
row budget when the run supplies it.

The same two trajectories also record gas crossing the four faces of each
TP2D satellite observation window. For reconstructed moments in the tight
left window, halving the step changes net horizontal inflow by −2.560 cm²
and vertical inflow by +2.030 cm², giving −0.530 cm² terminal gas. In the
left window expanded by one satellite radius, the changes are −0.015 and
+0.517 cm², giving +0.502 cm². The tight right window instead gains
2.508 cm². These local budgets resolve transport in fixed cells; their signs
depend on the window. Across all 18 comparisons, the maximum discrepancy
between the change in terminal gas and the sum of the four flux changes
is below 8e−16 m². The archived comparison includes both sides and three
window sizes for each method.

The [prescribed reversing-vortex control](HYSING-REVERSING-VORTEX.md)
uses the same carried- and reconstructed-moment gas updates in a flow whose
terminal disk is known analytically. It measures shape error separately
from total gas-area drift without coupling to momentum or pressure.

The [complete 2–3 s four-grid comparison](HYSING-FULL-BREAKUP-GRIDS.md)
reports all three transport methods against the published trajectories
and terminal contours, including the 64-cell reconstructed-moment run.
