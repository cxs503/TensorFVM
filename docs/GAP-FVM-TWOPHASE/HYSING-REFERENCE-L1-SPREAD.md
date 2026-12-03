# How closely can one numerical field agree with all three Hysing terminal contours?


## Time-integrated disagreement between reference trajectories

For each of the three published histories interpolate speed, centroid and circularity on the union of original reference and solver knots, from 0.01 s to 3 s. The three reference groups have equal weight. Write their pointwise arithmetic mean as μ. The mean across groups of the time-averaged squared solver errors equals the time-averaged squared solver distance to μ plus the time-averaged reference variance. Integrate each linear segment's square exactly. Verify the variance independently from the three pairwise squared distances, and recover the pooled error from the individually archived group RMS values. The reference spread is a lower bound on this particular pooled misfit, without any assumption that the group mean is the true motion.

| Case | Cells/diameter | Pressure link | Curvature | Pooled speed RMS (mm/s) | Reference RMS floor (mm/s) | Solver to mean (mm/s) |
|---:|---:|---|---|---:|---:|---:|
| 1 | 8 | arithmetic | nearest | 4.7682 | 0.2166 | 4.7633 |
| 1 | 8 | one-cell strip | nearest | 3.2338 | 0.2166 | 3.2266 |
| 1 | 16 | arithmetic | nearest | 1.8379 | 0.2166 | 1.8251 |
| 1 | 16 | one-cell strip | nearest | 1.7278 | 0.2166 | 1.7141 |
| 1 | 32 | arithmetic | nearest | 0.7608 | 0.2166 | 0.7294 |
| 1 | 32 | one-cell strip | nearest | 0.5498 | 0.2166 | 0.5053 |
| 2 | 8 | arithmetic | nearest | 21.5299 | 2.2409 | 21.4129 |
| 2 | 16 | arithmetic | nearest | 5.0171 | 2.2409 | 4.4888 |
| 2 | 32 | arithmetic | nearest | 4.0199 | 2.2409 | 3.3374 |
| 2 | 24 | arithmetic | nearest | 3.2700 | 2.2409 | 2.3815 |
| 2 | 8 | arithmetic | weighted | 21.4437 | 2.2409 | 21.3263 |
| 2 | 16 | arithmetic | weighted | 4.7425 | 2.2409 | 4.1797 |
| 2 | 32 | arithmetic | weighted | 4.3443 | 2.2409 | 3.7218 |

Case 1 uses the complete tank. Case 2 here uses the mirrored half-tank. From 24 to 32 cells per diameter the nearest-frame Case 2 speed moves farther from the reference mean. In Case 1 at 32 cells per diameter, using the finite-width pressure link reduces the solver-to-mean speed RMS. The machine-readable archive also gives the centroid and circularity budgets.

[Thirteen trajectories and their squared-error budgets](artifacts/leg_hysing/three_reference_trajectory_spread.json) · [Original groups, material cases and reference files](HYSING-FEATFLOW.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_trajectory_spread.py reference-ff/src/assets/files/bubble2 "$d/case1_three_grid_plic_pressure_histories.json" "$d/half_tank_three_grid_case2.json" "$d/half_tank_case2_24.json" "$d/weighted_frame_half_histories.json" --check-against "$d/three_reference_trajectory_spread.json"
```

Project the three original contours to identical finite-volume cells, including the two cell-centred first moments. For each scalar coordinate the median minimizes the sum of absolute differences to TP2D, FreeLIFE and MooNMD. Sum these minima and divide by three to obtain the smallest mean L1 error possible for independently chosen coordinates. The area median is a valid fraction field; imposing the benchmark gas mass, the interface dynamics or joint feasibility of both moments may increase the minimum. Independently, half the largest pairwise L1 distance bounds the worst-group error from below by the triangle inequality.

The last two columns give the actual three-reference mean L1 minus the median lower bound on the same grid. They use the two feedback branches with matched donor momentum from 2.95 to 3 s. This comparison measures simultaneous agreement with the three published fields. It does not assign probabilities to reference solutions. [Published field checksums and pair distances](artifacts/leg_hysing/reference_l1_spread.json) · [Actual solver errors](HYSING-COUPLED-MOMENT-FEEDBACK.md)

| Cells per diameter | Observable | Minimum unconstrained mean L1 | Lower bound on worst L1 | PLIC mean above floor | Moments mean above floor |
|---:|---|---:|---:|---:|---:|
| 16 | Full area (cm²) | 64.618 | 72.759 | 159.86 | 162.92 |
| 16 | Skirt (cm²) | 22.504 | 23.362 | 40.508 | 40.36 |
| 16 | First moments (m³) | 6.9345e-05 | 9.1031e-05 | 0.00017311 | 0.00017167 |
| 32 | Full area (cm²) | 74.427 | 95.2 | 45.316 | 44.364 |
| 32 | Skirt (cm²) | 27.058 | 32.946 | 18.578 | 18.537 |
| 32 | First moments (m³) | 3.0677e-05 | 3.8973e-05 | 2.288e-05 | 2.2699e-05 |
| 64 | Full area (cm²) | 75.669 | 97.663 | 27.684 | 27.576 |
| 64 | Skirt (cm²) | 27.476 | 33.948 | 11.347 | 11.328 |
| 64 | First moments (m³) | 1.0945e-05 | 1.3966e-05 | 4.4924e-06 | 4.5274e-06 |

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_reference_spread.py "$FEATFLOW" --cpd 16 32 64
```

## Simultaneous agreement at the physical gas area

An incompressible two-dimensional bubble initialized from the exact disc has area π(0.25 m)². The coordinatewise median of the three terminal contours can have a different total. To impose the physical area, move fractions from the median toward the outer reference in the required direction. Each unit of area moved costs one third of a unit in mean L1 until that capacity is exhausted. Any further change costs one full unit. These slopes follow by counting the three absolute-value terms in each cell. Maximizing use of the first interval gives the exact minimum over bounded cell fractions with the specified total area. It does not impose topology or the equations of motion.

| Cells per diameter | Median area (cm²) | Required change (cm²) | Unconstrained minimum (cm²) | Fixed-area minimum (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 1969.467 | −5.972 | 61.135 | 63.126 |
| 16 | 1964.717 | −1.222 | 64.618 | 65.025 |
| 32 | 1940.288 | +23.207 | 74.427 | 82.163 |
| 64 | 1939.627 | +23.868 | 75.669 | 83.625 |

For the 32-cell height/facet phase experiment with the exact disc, the normal-linear moment branch has a three-group mean L1 of 178.37 cm² and the donor-centroid branch has 162.57 cm². Their respective excesses above the attainable fixed-area minimum are 96.21 and 80.40 cm². This floor applies to mean error across all three groups. An individual error can fall below it. Reproduce the bounds with the command above using `--cpd 8 16 32 64`. [Reference measurements](artifacts/leg_hysing/reference_l1_spread.json) · [Coupled errors](artifacts/leg_hysing/donor_transverse_moment_32.json)

## Where the terminal field differs from all three contours

At each cell, sort the reference gas fractions and clip the numerical fraction to their range. Each unit area by which the numerical solution falls below all three or exceeds all three adds one unit to the mean L1. Within their range, each unit distance of the clipped fraction from the median adds one third of a unit. The sum of these three penalties and the unconstrained median floor equals the observed three-group mean L1 exactly. Use the unconstrained floor in this decomposition even for a mass-conserving solver, since part of the penalties can be required by overall gas area.

The table reports cm² for the moment branch from 2 to 3 s at 32 cells per diameter. Full-field and skirt rows overlap. Each case uses an integrated initial disc and material momentum.

| Model | Region | Deficit below all | Excess above all | Within-band penalty | Mean L1 |
|---|---|---:|---:|---:|---:|
| Height/facet | full | 32.13 | 44.05 | 27.77 | 178.37 |
| Height/facet | skirt | 0.00 | 5.08 | 7.00 | 39.13 |
| Height/facet with donor centroid | full | 30.57 | 31.55 | 26.02 | 162.57 |
| Height/facet with donor centroid | skirt | 0.00 | 4.85 | 6.85 | 38.77 |
| Height/parabola | full | 20.16 | 25.80 | 25.49 | 145.88 |
| Height/parabola | skirt | 0.00 | 7.62 | 7.06 | 41.74 |

Reproduce with the command below. Repeat once with `--donor-tangent` and once with `--phase-curvature height_parabola`. The [record](artifacts/leg_hysing/terminal_cellwise_envelope_32.json) contains the native PLIC controls, skirt balances and reference hashes.

```sh
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 32 --start 2 --paired-phase --material-momentum --exact-disc
```

## Minimum error at the numerical gas area in each horizontal row

Keeping the numerical gas area in each row fixes its vertical distribution while allowing arbitrary lateral redistribution within that row. Apply the fixed-area minimization above separately to each row and sum the minima. Subtract the global fixed-area minimum to measure the penalty imposed by the vertical distribution. Subtract the row-constrained minimum from the observed mean L1 to measure the remaining penalty from lateral placement. These are attainable bounds over bounded fractions. They relax interface connectivity, smoothness and the equations of motion.

The table gives terminal mean L1 in cm² from the same 2–3 s native PLIC and carried-moment runs. The order in each pair is native PLIC / carried moments.

| Cells per diameter | Fixed-total minimum | Row inventory penalty | Lateral placement penalty | Observed mean |
|---:|---:|---:|---:|---:|
| 8 | 63.13 | 502.33 / 567.63 | 18.20 / 28.65 | 583.66 / 659.40 |
| 16 | 65.03 | 103.93 / 118.51 | 21.40 / 36.14 | 190.36 / 219.68 |
| 32 | 82.16 | 19.50 / 40.78 | 19.38 / 22.94 | 121.04 / 145.88 |
| 64 | 83.62 | 14.07 / 11.09 | 9.24 / 12.35 | 106.94 / 107.07 |

At 64 cells the two transports give nearly identical mean errors. Carried moments reduce the row inventory penalty by 2.98 cm² while increasing the lateral placement penalty by 3.11 cm². In the height interval 0.5–1.0 m the lateral penalties are 9.23 and 10.11 cm² respectively. This interval accounts for almost all of the native PLIC lateral penalty and 82% of the carried-moment lateral penalty. The paired comparison therefore localizes a candidate region for examining the horizontal gas flux. [Row-by-row floors and observed errors at four resolutions](artifacts/leg_hysing/row_constrained_floor.json)

Reproduce each grid by selecting its resolution in the command below. The row budget is stored under each method's `row_constrained_area` key. The linear-program regression minimizes the three full cellwise L1 distances with bounded fractions, once with a total-area constraint and once with a separate constraint for each row.

```sh
PYTHONPATH=src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 64 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes
```

## Cost of imposing lateral reflection symmetry

The initial disc and channel are invariant under reflection about the
vertical centreline. The three published Case 2 contours at 3 s differ
in their departure from this symmetry. For one reference field f, the
minimum area L1 error of any symmetric field is half of the integrated
absolute difference between f and its reflection (no total-area constraint).
This follows from the triangle inequality on each pair of reflected cells;
any common fraction between their two reference values attains the bound.

| Cells per diameter | Single TP2D floor | Single FreeLIFE floor | Single MooNMD floor | Fixed-area three-group floor | Fixed-area symmetric floor |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.262 | 13.352 | 0.025 | 63.12577 | 63.12577 |
| 16 | 0.314 | 17.186 | 0.029 | 65.02548 | 66.57825 |
| 32 | 0.344 | 21.964 | 0.032 | 82.16316 | 82.16319 |
| 64 | 0.352 | 24.647 | 0.038 | 83.62479 | 83.62521 |

All entries are cm². The last two columns minimize the arithmetic mean
of the three errors at the initial disc area. Reflecting each of the three
reference grids gives a six-field objective. Averaging any minimizer with
its reflection preserves area and attains a symmetric optimum by convexity.
Starting at zero gas fraction, the cellwise mean absolute error has slope
2k/6 − 1 after crossing k ordered observations. Filling the available
capacity in increasing slope order gives the constrained minimum.

At 64 cells the symmetry constraint adds about 0.00042 cm² to the joint
floor, while symmetry alone costs at least 24.647 cm² against FreeLIFE
individually. A separate sparse linear program assigns one fraction to
each pair of reflected cells and enforces total area explicitly. Its
optimum agrees with the slope calculation within 5.21e−17 m² on all four
grids. These floors measure reference compatibility, not the observed error
of a bubble solver.

```sh
PYTHONPATH=src:scripts python scripts/verify_hysing_reference_spread.py "$FEATFLOW" --cpd 8 16 32 64 --check-reflection-lp
```

[Source hashes, individual floors and linear-program results](artifacts/leg_hysing/reference_l1_spread.json)

## Mirror averaging the computed Case 2 field

At 3 s, reflect each computed gas fraction about the vertical centreline and
average the original and reflected fractions in each cell. This preserves
each horizontal row's gas area. The projection distance is the integrated
absolute change in gas fraction. The signed columns give the projected
field's area error minus the original field's area error against the named
FEATFLOW contour. All values below are in cm², on the 32-cells-per-diameter mesh.

| Feedback step factor | Donor | Projection distance | TP2D change | FreeLIFE change | MooNMD change |
|---:|---|---:|---:|---:|---:|
| 1 | PLIC | 4.315 | 0.016 | −0.835 | −0.476 |
| 1 | Carried moments | 8.406 | 0.000 | 0.030 | −0.098 |
| 1 | Reconstructed moments | 11.709 | 0.000 | −0.544 | −0.540 |
| 0.5 | PLIC | 3.373 | 0.000 | −1.864 | 0.000 |
| 0.5 | Carried moments | 5.657 | 0.000 | 0.016 | −0.139 |
| 0.5 | Reconstructed moments | 11.907 | −0.692 | 0.001 | −0.105 |

The largest change against an individual reference is a 1.864 cm² reduction
for half-step PLIC against FreeLIFE. Averaging the final field affects
this error much less than the 24.647 cm² symmetry floor measured against
FreeLIFE on the finer 64-cell mesh. The table measures post-processing
at one time and gives no bound on the effect of imposing symmetry during
time integration.

Use the pinned reference checkout above and its data directory as REF.
Run the following for F equal to 1 and 0.5. Each method's terminal_reflection
entry reports the area change, projection distance and three raw and projected
errors in m². The original contour errors and all accepted history samples
match the archived runs at both step sizes.

```sh
PYTHONPATH=src:scripts python scripts/verify_hysing_moment_feedback.py "$REF" \
  --cpd 32 --start 2 --paired-phase --material-momentum --exact-disc \
  --phase-curvature height_parabola --window-fluxes --compare-reconstructed-transport \
  --feedback-dt-factor "$F"
PYTHONPATH=.:src:scripts python -m pytest -q tests/test_hysing_gate.py -k reflection
```

[Full-precision terminal errors and reference hashes](artifacts/leg_hysing/terminal_reflection_32.json)


## Continuous polygon agreement and a 24-cell Case 2 half tank

Integrate the three original terminal FEATFLOW polygons over the full tank and over y < 0.8125 m. Intersections are computed by inclusion–exclusion from unions of the original line segments. They partition each region into areas covered by exactly k reference groups, for k from zero to three. Classifying the two- and three-vote areas as gas minimizes the mean symmetric difference against the three polygons. The unconstrained minimum equals one third of the area with one or two votes.

To match a specified gas area S, assign gas to regions in descending vote count until S is exhausted. If the integral of votes in the selected gas region is V and the three individual reference areas sum to R, the constrained minimum mean difference is (R + 3S − 2V)/3. This optimum allows arbitrary placement with no flow or topology constraints. The actual excess over it measures how much error remains at the simulated area. A synthetic three-rectangle test checks the minimum against analytic values. Integration grids of 8 and 16 cells per diameter reproduce the same report within regression tolerances.

The additional 24-cell half tank uses the local phase and material mirrors, arithmetic pressure links, nearest-facet parabolic curvature and the same rest initial condition as the 8/16/32 comparison. It reaches 3 s in 6,648 steps. Against TP2D its 0.01–3 s rise-speed RMS error is 2.6284 mm/s and its full/skirt Jaccard values are 0.91226/0.32441. The skirt overlap is higher than at 16 and 32 cells per diameter. The following mean differences weight the three reference groups equally. All areas are in cm².

| Cells/diameter | Simulated skirt | Measured mean difference | Unconstrained minimum | Increase from area constraint | Excess at fixed area |
|---:|---:|---:|---:|---:|---:|
| 8 | 234.868 | 242.726 | 27.862 | 175.010 | 39.854 |
| 16 | 48.148 | 71.046 | 27.862 | 11.914 | 31.270 |
| 24 | 30.902 | 47.595 | 27.862 | 6.166 | 13.567 |
| 32 | 11.459 | 41.724 | 27.862 | 0.315 | 13.547 |

[Continuous polygon partitions, hashes, full and skirt comparisons](artifacts/leg_hysing/half_tank_polygon_consensus.json) · [All accepted 24-cell states and terminal overlap integrals](artifacts/leg_hysing/half_tank_case2_24.json) · [8/16/32-cell histories](artifacts/leg_hysing/half_tank_three_grid_case2.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 24 --mirrored-half --end 3 --terminal-shape --check-against "$d/half_tank_case2_24.json" >/dev/null
for n in 8 16; do
  python scripts/verify_hysing_polygon_consensus.py "$ref" "$d/half_tank_three_grid_case2.json" "$d/half_tank_case2_24.json" --integration-grid "$n" --check-against "$d/half_tank_polygon_consensus.json" >/dev/null || exit 1
done
```


## Extending the Case 2 half tank to 48 cells per diameter

At 48 cells per diameter the left half tank has 48 × 192 cells and uses h = 0.5/48 m. The original pressure, phase transport, material mirror, curvature and initial disk match the four meshes above. The trajectory reaches 3 s in 26,648 accepted steps. Reference RMS errors cover the same 0.01–3 s observation interval.

| Independent group | Speed RMS (mm/s) | Whole Jaccard | Skirt Jaccard |
|---|---:|---:|---:|
| TP2D | 1.6550 | 0.970212 | 0.15466 |
| FreeLIFE | 5.5681 | 0.91364 | 0.0213988 |
| MooNMD | 2.6430 | 0.947568 | 0.0108707 |

The mean skirt symmetric difference is 33.949 cm². Three-reference disagreement contributes a minimum 27.862 cm², the gas area constraint adds 2.335 cm², and the reconstruction exceeds the fixed-area floor by 3.753 cm². Independent reference integrations at 8 and 16 cells per diameter agree.

[48-cell accepted states, hashes and external comparisons](artifacts/leg_hysing/half_tank_case2_48.json) · [48-cell reference-area bounds](artifacts/leg_hysing/half_tank_polygon_consensus_48.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
ref=reference-ff/src/assets/files/bubble2
python scripts/verify_hysing_pressure_link_history.py "$ref" --case 2 --cpd 48 --mirrored-half --end 3 --terminal-shape --check-against "$d/half_tank_case2_48.json" >/dev/null
python scripts/verify_hysing_polygon_consensus.py "$ref" "$d/half_tank_case2_48.json" --integration-grid 16 --check-against "$d/half_tank_polygon_consensus_48.json"
```


## Effect of a one-cell pressure strip on the Case 2 skirt

Restart each mirrored half tank from the same quiescent disk, varying only the interior-face density rule. Integrate speed on the common 0.01–3 s interval. Use reconstructed final contours at 3 s for the skirt below the published cut. Report equal-weight comparisons to the three original FEATFLOW groups, and independently integrate the reference polygons on two partitions.

| Cells/diameter | Pressure link | Steps | Speed RMS to group mean (mm/s) | Mean skirt difference (cm²) | Excess at fixed area (cm²) |
|---:|---|---:|---:|---:|---:|
| 24 | arithmetic | 6648 | 2.3815 | 47.595 | 13.567 |
| 24 | one cell | 6638 | 2.7800 | 55.356 | 23.122 |
| 32 | arithmetic | 11791 | 3.3374 | 41.724 | 13.547 |
| 32 | one cell | 11818 | 2.9700 | 37.545 | 7.636 |

[Full trajectories for the pressure-strip runs](artifacts/leg_hysing/half_tank_case2_finite24_32.json) · [Reference-area and placement errors](artifacts/leg_hysing/half_tank_case2_pressure_strip_consensus.json) · [Time-integrated physical observables](artifacts/leg_hysing/half_tank_case2_pressure_strip_spread.json).

Use the reference checkout above. Run once for each resolution.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 24 32; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --cpd "$n" --mirrored-half --end 3 --terminal-shape --pressure-link-width 1 --check-against "$d/half_tank_case2_finite24_32.json" >/dev/null || exit 1
done
```


## Three-grid verification of the Case 2 skirt pressure response

Restart each mirrored half tank from the same quiescent disk, varying only the interior-face density rule. Integrate speed on the common 0.01–3 s interval. Use reconstructed final contours at 3 s for the skirt below the published cut. Report equal-weight comparisons to the three original FEATFLOW groups, and independently integrate the reference polygons on two partitions.

| Cells/diameter | Pressure link | Steps | Speed RMS to group mean (mm/s) | Mean skirt difference (cm²) | Excess at fixed area (cm²) |
|---:|---|---:|---:|---:|---:|
| 24 | arithmetic | 6648 | 2.3815 | 47.595 | 13.567 |
| 24 | one cell | 6638 | 2.7800 | 55.356 | 23.122 |
| 32 | arithmetic | 11791 | 3.3374 | 41.724 | 13.547 |
| 32 | one cell | 11818 | 2.9700 | 37.545 | 7.636 |
| 48 | arithmetic | 26648 | 2.9248 | 33.949 | 3.753 |
| 48 | one cell | 26654 | 3.7331 | 33.199 | 1.603 |

[48-cell pressure-strip trajectory](artifacts/leg_hysing/half_tank_case2_finite48.json) · [Reference-area and placement errors](artifacts/leg_hysing/half_tank_case2_pressure_strip_consensus48.json) · [Time-integrated physical observables](artifacts/leg_hysing/half_tank_case2_pressure_strip_spread48.json).

Use the reference checkout above. Run once for each resolution.

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 48; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --cpd "$n" --mirrored-half --end 3 --terminal-shape --pressure-link-width 1 --check-against "$d/half_tank_case2_finite48.json" >/dev/null || exit 1
done
```

At 48 cells per diameter, compare [equal physical windows](artifacts/leg_hysing/half_tank_case2_pressure_strip_late48.json). Each cell in the table gives the signed solver-minus-reference error in centroid speed and gas speed (mm/s).

| Link | Interval (s) | TP2D | FreeLIFE | MooNMD |
|---|---|---:|---:|---:|
| arithmetic | 2.25–3 | +4.9761 / +1.6257 | +14.4819 / +10.4277 | +3.9941 / +4.3037 |
| arithmetic | 2.625–3 | +4.4862 / +2.3190 | +15.7287 / +11.9004 | +4.4811 / +4.8862 |
| one cell | 2.25–3 | -0.7477 / -4.2109 | +8.7580 / +4.5912 | -1.7298 / -1.5328 |
| one cell | 2.625–3 | -1.7259 / -3.9802 | +9.5167 / +5.6011 | -1.7309 / -1.4131 |

```bash
python scripts/compare_hysing_late_windows.py reference-ff/src/assets/files/bubble2 "$d/half_tank_case2_48.json" "$d/half_tank_case2_finite48.json" --check-against "$d/half_tank_case2_pressure_strip_late48.json"
```
