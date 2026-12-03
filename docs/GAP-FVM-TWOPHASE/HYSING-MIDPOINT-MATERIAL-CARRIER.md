# A projected midpoint carrier for Hysing material transport

Use Case 2 in SI units. From the common 2 s warm state, clone the centroid-band solution. In the clone, advance a private copy of the complete phase, momentum and pressure state by half of the candidate step. Use the predicted projected MAC velocity to integrate the full-step gas flux from the original interface. Advect liquid with the complement of that gas transfer in the predicted total volume flux. The momentum being transported still comes from the original state. If the predicted stability limit is smaller than the trial interval, reduce the duration and repeat the prediction from the original state. All comparison branches share the resulting clock. The predictor requires an extra half-step solve each time. Momentum sources, diffusion and projection continue to use their existing discretizations.

## Independent accelerating slab

A gas slab initially occupies 0.41–0.79 m of a column. Prescribe uniform vertical acceleration of +0.8 or −0.8 m/s² from rest for 0.25 s. The exact shift is ±25 mm. Integrate phase area and first moments on the same grid using the start velocity or the exact temporal midpoint velocity. For constant acceleration the start-sampled displacement error has magnitude 25/N mm for N steps. For 1, 2 and 4 steps the midpoint centroid error stays below 1e-12 m in both directions. The full simulation obtains the carrier by projection. This analytic control isolates time sampling in phase transport. [Analytic dimensions, signed centroid errors and area and moment errors](artifacts/leg_hysing/accelerating_slab_carrier.json)

## Matched two-phase feedback from 2 to 3 s

Each pair reads step-start carrier → predicted midpoint carrier. Terminal area L1 integrates the absolute cellwise difference against each independent polygon. The reported rise speed uses the normal-linear subcell observation shared by both arms. Standard Case 2 material properties, walls and the six independent reference inputs are described in the [coupled setup](HYSING-COUPLED-CENTROID-BAND-FLUX.md).

| Cells/diameter | Step factor | Common steps | TP2D (cm²) | FreeLIFE (cm²) | MooNMD (cm²) | Rise speed (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.0 | 23 | 744.41 → 715.13 | 670.31 → 645.06 | 683.31 → 654.89 | 0.151756 → 0.154671 |
| 8 | 0.5 | 44 | 730.56 → 722.77 | 662.37 → 656.40 | 667.32 → 659.52 | 0.149509 → 0.150634 |
| 16 | 1.0 | 56 | 197.09 → 217.15 | 243.51 → 260.06 | 154.06 → 173.22 | 0.210279 → 0.208224 |

Compare methods within each row. Adaptive steps can differ from the earlier four-branch experiment. The reference rise-speed range at 3 s is 0.205356–0.216815 m/s. The archive preserves gas conservation and window budgets, the pressure difference with its constant gauge removed, and all three independent contour errors. [Terminal regression and reference digests](artifacts/leg_hysing/coupled_midpoint_carrier.json)

```sh
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_midpoint_slab.py
python -m pytest -q tests/test_hysing_midpoint_carrier.py
for pair in '8 1' '8 0.5' '16 1'; do
  set -- $pair
  python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 \
    --cpd "$1" --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola \
    --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes \
    --compare-centroid-bands --compare-midpoint-carrier --feedback-dt-factor "$2" > "midpoint-$1-$2.json" || exit 1
  python scripts/check_hysing_centroid_feedback.py --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_midpoint_carrier.json "midpoint-$1-$2.json" || exit 1
done
```

## Smooth-interface control with Hysing Case 1

Keep the 1 × 2 m tank, 0.5 m bubble diameter, exact initial area, gravity of 0.98 m/s² and the same 2–3 s comparison protocol. In Case 1 the gas density is 100 kg/m³, its dynamic viscosity is 1 Pa·s and the surface tension is 24.5 N/m. The liquid remains at 1000 kg/m³ and 10 Pa·s. With scales D, U = √(gD) and liquid density, Re = 35 and Eo = 10. The single intact terminal outline in the TP2D reference yields no detached-satellite observation windows. Read the Case 1 trajectories and polygons for all three groups, retaining their source digests and the common checkpoint clock.

For each scalar pair below the first value uses the step-start centroid-band carrier and the second the projected midpoint. The area L1 is the sum of absolute cell-area differences against the individual contours. Circularity is 2√(πA)/P measured from the numerical contour; compare the published terminal values 0.920648 (TP2D), 0.920157 (FreeLIFE), and 0.920707 (MooNMD).

| Cells/diameter | Steps | TP2D L1 (cm²) | FreeLIFE L1 (cm²) | MooNMD L1 (cm²) | Subcell rise (m/s) | Circularity |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 51 | 200.798 → 198.635 | 209.429 → 209.427 | 201.010 → 198.847 | 0.179930 → 0.180079 | 0.910324 → 0.913491 |
| 16 | 143 | 163.084 → 170.063 | 162.726 → 170.175 | 161.592 → 168.734 | 0.178590 → 0.179547 | 0.897363 → 0.897860 |

The independent speeds are near 0.194 m/s in Case 1. Both material cases have separate warm and coupled restart files. The area, rise-speed and circularity discrepancies have different units and are archived individually. [Case 1 results, individual reference observations and input digests](artifacts/leg_hysing/case1_coupled_midpoint_carrier.json)

Use the reference checkout and Python environment above.

```sh
for n in 8 16; do
  python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 \
    --case 1 --cpd "$n" --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola \
    --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes \
    --compare-centroid-bands --compare-midpoint-carrier > "case1-$n.json" || exit 1
  python scripts/check_hysing_centroid_feedback.py --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case1_coupled_midpoint_carrier.json "case1-$n.json" || exit 1
done
python -m pytest -q tests/test_hysing_feedback_case.py
```

## Separate time-step sensitivity from physical trajectory error

Use eight cells per initial diameter and the shared 2 s restart for each material case. Compare the full and half adaptive stability factors over 2–3 s. At the union of accepted times, linearly interpolate each numerical history and integrate the squared difference exactly. Compare each run separately to the original TP2D, FreeLIFE and MooNMD time histories using all published time knots. The trajectory rise speed uses the whole-bubble observation recorded in each frame. The terminal subcell velocity reported above is a separate observation.

| Case | Method | Full / half accepted steps | Step-change RMS circularity | Step-change RMS height (mm) | Step-change RMS speed (mm/s) | TP2D speed RMS, full / half (mm/s) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Step-start | 51 / 101 | 0.002849 | 0.3374 | 1.9936 | 8.9253 / 10.7252 |
| 1 | Midpoint | 51 / 101 | 0.002733 | 0.4252 | 1.7868 | 8.8424 / 10.2535 |
| 2 | Step-start | 23 / 44 | 0.046283 | 1.3027 | 1.4241 | 57.6159 / 56.7120 |
| 2 | Midpoint | 23 / 44 | 0.043102 | 0.2679 | 1.3345 | 55.4601 / 55.7818 |

[Time-step sensitivity and all three published-group RMS discrepancies](artifacts/leg_hysing/carrier_time_refinement.json). Two time steps on one mesh measure sensitivity and cannot establish a time-convergence order. The independent check evaluated two Gauss points in each union interval.

Repeat the preceding 8-cell coupled command with each case and the two feedback factors. Run the comparison from the repository root.

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for case in 1 2; do
  for factor in 1 .5; do
    python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 8 --case "$case" --feedback-dt-factor "$factor" --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > "case-$case-$factor.json" || exit 1
  done
  python scripts/verify_hysing_carrier_time_refinement.py reference-ff/src/assets/files/bubble2 "case-$case-1.json" "case-$case-.5.json" --check-archive || exit 1
done
```

## Case 2 on the 32-cell grid

Start both material carriers from the common 2 s checkpoint and advance to 3 s over 120 shared accepted steps. Assess the two-dimensional terminal shape with the absolute cell-area errors and the normalized vertical distribution with the mean transport distance. Replaying the terminal checkpoint reproduces the original pressure, velocity and contour observations. Independent subrow quadrature and the gas centroid checks use the archived row areas.

| Group | Step-start / midpoint area L1 (cm²) | Step-start / midpoint vertical transport (mm) |
|---|---:|---:|
| TP2D | 111.7979 / 127.4923 | 3.5194 / 4.3977 |
| FreeLIFE | 195.3657 / 207.8769 | 15.5998 / 16.2480 |
| MooNMD | 100.6051 / 110.1565 | 3.9263 / 4.7597 |

The two subcell rise speeds are 0.2148100 and 0.2151480 m/s. [Terminal observations, conservation and six reference input digests](artifacts/leg_hysing/coupled_midpoint_carrier32.json) · [Row inventories and directional transport](artifacts/leg_hysing/midpoint_vertical_distance32.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 32 --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > midpoint32.json
python scripts/check_hysing_centroid_feedback.py --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/coupled_midpoint_carrier32.json midpoint32.json
python scripts/verify_hysing_vertical_distance.py midpoint32.json
```

## Smooth Case 1 at 16 cells per initial diameter

From a shared 2 s state, the full and half factors require 143 and 285 accepted steps to reach 3 s. For midpoint transport the speed RMS change falls from 1.787 mm/s on the 8-cell mesh to 0.339 mm/s here. The 16-cell TP2D speed RMS discrepancy changes from 6.472 to 6.389 mm/s. The smaller step changes this discrepancy by only 0.083 mm/s. The step-start transport gives 0.674 mm/s step sensitivity and 6.944 / 6.395 mm/s discrepancy. The two-point Gauss rule on the union of temporal knots independently reproduces the reported integrals for all three reference groups, both transport methods and all three observables. Two step factors quantify sensitivity at fixed mesh and restart.

[Accepted-time bubble observations](artifacts/leg_hysing/carrier_time_case1_16_histories.json) · [RMS comparison, independent input hashes and step counts](artifacts/leg_hysing/carrier_time_refinement_case1_16.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 16 --case 1 --feedback-dt-factor 1 --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > case1-16-1.json
python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 16 --case 1 --feedback-dt-factor .5 --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > case1-16-.5.json
python scripts/verify_hysing_carrier_time_refinement.py reference-ff/src/assets/files/bubble2 case1-16-1.json case1-16-.5.json --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/carrier_time_refinement_case1_16.json
```

## Deforming Case 2 at 16 cells per diameter

Use the same 2–3 s comparison and the Case 2 densities, viscosities and surface tension. The two runs accept 56 and 115 steps. The full and half histories and the three published independent reference histories are interpolated at their respective time knots. An independent two-point Gauss integration verifies each RMS difference.

| Method | Step-change speed RMS (mm/s) | TP2D full / half RMS (mm/s) | Step-change circularity RMS |
|---|---:|---:|---:|
| centroid_bands | 1.1964 | 10.9066 / 11.2888 | 0.006455 |
| midpoint_carrier | 0.6020 | 11.3272 / 11.3883 | 0.006643 |

[Both accepted histories](artifacts/leg_hysing/carrier_time_case2_16_histories.json) · [Three-group reference errors and input hashes](artifacts/leg_hysing/carrier_time_refinement_case2_16.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 16 --case 2 --feedback-dt-factor 1 --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > case2-16-1.json
python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --cpd 16 --case 2 --feedback-dt-factor .5 --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > case2-16-.5.json
python scripts/verify_hysing_carrier_time_refinement.py reference-ff/src/assets/files/bubble2 case2-16-1.json case2-16-.5.json --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/carrier_time_refinement_case2_16.json
```

## Three adaptive factors during Case 2 breakup

Start at the same 2 s state on each mesh. Use the full, half and quarter stability factors through 3 s. On the union of accepted times evaluate successive changes (half minus full, quarter minus half). Two Gauss points per interval integrate both the squared norms and the signed inner product of linearly interpolated changes exactly. The cosine divides that inner product by both norms. A negative value indicates opposing changes averaged over the window. Each level is also compared independently to the three FEATFLOW groups.

| Cells / diameter | Carrier | Accepted steps | Speed RMS changes (mm/s) | Successive RMS ratio | Cosine |
|---:|---|---:|---:|---:|---:|
| 8 | centroid_bands | 23 / 44 / 88 | 1.4241 / 0.5424 | 0.381 | +0.812 |
| 8 | midpoint_carrier | 23 / 44 / 88 | 1.3345 / 0.4516 | 0.338 | +0.928 |
| 16 | centroid_bands | 56 / 115 / 233 | 1.1964 / 0.4795 | 0.401 | +0.780 |
| 16 | midpoint_carrier | 56 / 115 / 233 | 0.6020 / 0.3472 | 0.577 | +0.790 |

The ratios describe whole-window changes under adaptive stability factors. The underlying step sequences and reconstruction can change across runs. A temporal order of accuracy would require additional asymptotic evidence.

[All changes, independent errors and hashes](artifacts/leg_hysing/breakup_quarter_time_steps.json) · [Three accepted-time histories per grid](artifacts/leg_hysing/breakup_three_step_histories.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 8 16; do
  for f in 1 .5 .25; do
    python scripts/verify_hysing_moment_feedback.py reference-ff/src/assets/files/bubble2 --case 2 --cpd "$n" --feedback-dt-factor "$f" --start 2 --exact-disc --paired-phase --material-momentum --phase-curvature height_parabola --donor-tangent --affine-phase-velocity --checkpoint-dir .hysing-coupled-cache --window-fluxes --compare-centroid-bands --compare-midpoint-carrier > "/tmp/bubble-$n-$f.json" || exit 1
  done
  python scripts/verify_hysing_carrier_time_refinement.py reference-ff/src/assets/files/bubble2 "/tmp/bubble-$n-1.json" "/tmp/bubble-$n-.5.json" --quarter "/tmp/bubble-$n-.25.json" --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/breakup_quarter_time_steps.json || exit 1
done
```
