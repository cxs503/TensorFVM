# Gravitational potential at reconstructed PLIC facets

The sealed transient PLIC solver can evaluate the gravitational pressure jump at its own reconstructed interface. On each interior MAC face it adds g(Y−y)Δρ/Δs to the force per unit volume before projection. Here y is the face elevation and Y is the average elevation of the adjacent mixed-cell segment midpoints. A jump between two pure cells lies on their shared face. Initial hydrostatic pressure integrates the same discrete vertical weight. An off-grid horizontal layer remains at rest under both total and reduced pressure. [Known-graph derivation and controls](HYSING-SIDEWALL-POTENTIAL.md)

## Interfacial waves

The 1 m sealed square uses the density contrast and capillary coefficient of Hysing Case 2, an inverted interface and reflected right-angle walls. For mode 8 the inviscid linear solution gives an initial rate of −6.50346 s⁻² and an amplitude ratio of 0.927724 at 0.15 s. Both configurations below use five-column height curvature. The rate uses the change in transported interface height. [Mode definition](HYSING-INTERFACIAL-MODES.md) · [Raw impulses and histories](artifacts/leg_hysing/plic_gravity_controls.json)

| Cells across box | Initial rate, standard / facet (s⁻²) | Final amplitude ratio, standard / facet |
|---:|---:|---:|
| 32 | −9.401 / −6.317 | 0.89715 / 0.92201 |
| 64 | −7.469 / −6.430 | 0.91800 / 0.92796 |
| 128 | −6.729 / −6.453 | 0.92599 / 0.92864 |

The unstable mode 6 has analytical amplitude ratio 1.06047. Facet gravity gives 1.05233, 1.05805 and 1.05952 on the same grids. At matched density ratio 2 and known curvature, the mode 8 release rates are −6.407, −6.320 and −6.312 s⁻². The density-ratio-1000 improvement does not establish convergence across contrasts.

The same release with the two Hysing viscosities has a different amplitude history. [Viscous two-layer reference and stress comparison](HYSING-VISCOUS-MODES.md)

## One complete capillary–gravity oscillation

Mode 8 has a linear period of 2.46381 s. Its first zero is at 0.61595 s and its amplitude ratios at half and full period are −1 and +1. The benchmark interpolates each signed zero crossing between successive time steps. Twice the interval between the first two crossings gives an independent numerical period estimate. The amplitude at the reference period includes phase and damping errors. [Full histories and measured crossings](artifacts/leg_hysing/plic_gravity_period.json)

| Cells across box | Gravity | First zero (s) | Period error | Half-period amplitude ratio | Full-period amplitude ratio |
|---:|---|---:|---:|---:|---:|
| 32 | standard | 0.53195 | -14.10% | -0.74485 | 0.36298 |
| 32 | facet | 0.59066 | -5.86% | -0.95999 | 0.88675 |
| 64 | standard | 0.58174 | -7.26% | -0.94649 | 0.86919 |
| 64 | facet | 0.61477 | -0.98% | -0.98883 | 0.97881 |
| 128 | standard | 0.60769 | -2.50% | -0.99273 | 1.00372 |
| 128 | facet | 0.61798 | +0.07% | -0.99489 | 0.99014 |

At 128 cells the period error with facet gravity falls to +0.07%, versus −2.50% for standard gravity. Its full-period amplitude is 0.99014. The standard force gives 1.00372, which is closer to unity at this particular observation time despite the larger measured phase error.

## Circular release and unit conversion

Cell-centred mean gas acceleration is compared with the independently refined finite-box potential solution at release. The entries are signed percentage errors. [Finite-box reference](HYSING-INITIAL-BUOYANCY.md) · [Facet gravity results](artifacts/leg_hysing/plic_gravity_controls.json)

| Cells across initial bubble | Case 1 standard / facet | Case 2 standard / facet |
|---:|---:|---:|
| 8 | −7.91 / −6.25 | −3.73 / −2.37 |
| 16 | −3.27 / −2.68 | −0.878 / −0.642 |
| 32 | −1.43 / −1.16 | −0.180 / −0.120 |
| 64 | −0.658 / −0.581 | −0.0212 / −0.0632 |

Four paired SI and bubble-unit runs at 8 and 16 cells per initial diameter pass the existing conversion tolerances through 0.1 s. Maximum relative gas-area drift is 6.0 × 10⁻¹⁵.

## Case 2 at 3 seconds

Both columns use the sampled initial disk, Youngs reconstruction, mass-consistent momentum, harmonic vertex viscosity, divergence curvature and AMG projection. The skirt scores measure intersection area divided by union area against three published contours. A score of one would indicate perfect overlap. [Facet runs, terminal geometry and drainage budgets](artifacts/leg_hysing/coupled_plic_gravity.json) · [Standard runs](HYSING-HALF-FACE-TRANSPORT.md)

| Cells across bubble | Gravity | Centroid (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | standard | 1.147396 | 0.221566 | 4 | < 1e-12 | 0.00262 | 0.05799 |
| 16 | facet | 1.149332 | 0.221996 | 4 | < 1e-12 | 0.00089 | 0.04422 |
| 32 | standard | 1.145425 | 0.220287 | 2 | < 1e-12 | 0.01961 | 0.13734 |
| 32 | facet | 1.145443 | 0.220091 | 2 | 0.01449 | 0.02959 | 0.04152 |
| 64 | standard | 1.142108 | 0.219137 | 0 | < 1e-12 | < 1e-12 | 0.00019 |
| 64 | facet | 1.142137 | 0.219112 | 0 | < 1e-12 | < 1e-12 | 0.00020 |

The 16-cell run has four detached contours with either gravity treatment. Facet gravity reduces FreeLIFE and MooNMD skirt overlap on this mesh. The complete rising-bubble results therefore warrant retaining the new force as an opt-in control.

At 64 cells both gravity treatments yield zero detached contours. Their terminal centroids differ by 0.029 mm and both TP2D skirt overlaps are below 1e-12.

At 32 cells both runs have two detached contours. Facet gravity gives each an area of 0.00000646 m², compared with 0.001044 m² for the larger digitized TP2D satellite. Its skirt overlap increases against TP2D and FreeLIFE but decreases against MooNMD. The slight TP2D overlap therefore provides limited evidence about the amount of detached gas. [Independent contour sampling](HYSING-SAMPLED-CONTOURS.md)

At the same 32-cell observation resolution, sampling the larger TP2D fragment gives 0.000839 m², about 130 times the facet-gravity result. Between 2.5 and 3 s, upward net gas export from the two donor boxes changes from 0.011804 to 0.011808 m² and inward export from 0.002049 to 0.002039 m². Both treatments drain more than 99% of the gas initially in these boxes. [Donor-box geometry and flux convention](HYSING-LATE-DRAINAGE.md)

## Rising-bubble trajectory

The solver records velocity and centroid at the independent TP2D, FreeLIFE and MooNMD sample times, interpolating between the enclosing steps. Each row gives the mean absolute error of the three cell-centre measurements at the nearest digitized times within 0.025 s. Each reference contributes one observation to each mean. The archive also gives the signed error against each individual reference. [All reference samples, brackets and reconstruction choices](artifacts/leg_hysing/plic_gravity_trajectory.json)

| Cells per initial diameter | Time window centre (s) | Speed MAE, standard / facet (m/s) | Height MAE, standard / facet (m) |
|---:|---:|---:|---:|
| 16 | 0.50 | 0.00070 / 0.00060 | 0.00128 / 0.00144 |
| 16 | 0.75 | 0.00245 / 0.00186 | 0.00055 / 0.00083 |
| 16 | 1.00 | 0.00111 / 0.00114 | 0.00103 / 0.00115 |
| 32 | 0.50 | 0.00116 / 0.00111 | 0.00124 / 0.00130 |
| 32 | 0.75 | 0.00193 / 0.00185 | 0.00052 / 0.00053 |
| 32 | 1.00 | 0.00129 / 0.00127 | 0.00102 / 0.00099 |
| 64 | 0.50 | 0.00161 / 0.00159 | 0.00112 / 0.00112 |
| 64 | 0.75 | 0.00174 / 0.00173 | 0.00056 / 0.00056 |
| 64 | 1.00 | 0.00156 / 0.00154 | 0.00107 / 0.00106 |

At 32 cells the speed MAE decreases by 0.00002–0.00008 m/s across the three windows. At 64 cells the decrease narrows to 0.00001–0.00002 m/s. The references give speed to three decimal places. These changes quantify sensitivity to the force discretization. At 1 s the 64-cell centroid MAE changes from 0.00107 to 0.00106 m.

## Reproduce

Run from the repository root using the benchmark Python dependencies. The terminal comparison reads the independent contours from a Lethe checkout.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ratio in 2 1000; do
  python scripts/verify_hysing_interfacial_mode.py --modes 6 8 --right-angle-sidewalls --matched-density-ratio "$ratio" --plic-gravity-potential
done
python scripts/verify_interfacial_mode_history.py --right-angle-sidewalls --plic-gravity-potential
python scripts/verify_interfacial_mode_history.py --cells 32 64 128 --modes 8 --curvature height_fourth --right-angle-sidewalls --period-fractions .25 .5 .75 1
python scripts/verify_interfacial_mode_history.py --cells 32 64 128 --modes 8 --curvature height_fourth --right-angle-sidewalls --period-fractions .25 .5 .75 1 --plic-gravity-potential
python scripts/verify_hysing_subcell_observables.py --cpd 16 32 64 --end 1
python scripts/verify_hysing_subcell_observables.py --cpd 16 32 64 --end 1 --plic-gravity-potential
python scripts/verify_hysing_initial_buoyancy.py --width 2 --plic-gravity-potential
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --plic-gravity-potential
python scripts/verify_hysing_late_drainage.py "$LETHE_CHECKOUT" --cpd 16 32 64 --pressure-preconditioner amg --geometric-overlap --plic-gravity-potential
```

## Gravity discretization during Case 2 breakup

The four-grid terminal comparison found that most of the FreeLIFE discrepancy at 64 cells per diameter comes from how much gas occupies each horizontal row. To test the force acting in that direction, `--compare-facet-gravity` clones the native PLIC and carried-moment branches at 2 s. In each clone the discrete gravitational jump uses the reconstructed facet elevation. All four branches use the same warm state, curvature and time steps. [64-cell row budgets](artifacts/leg_hysing/height_aligned_contours_64.json)

At eight cells per diameter and 22 common steps, facet gravity reduces speed RMS outside the published envelope from 37.874 to 36.032 mm/s for native PLIC and from 43.376 to 39.325 mm/s for carried moments. Against TP2D, FreeLIFE and MooNMD respectively, native PLIC terminal area errors increase from 618.81, 565.78 and 555.93 to 643.13, 583.50 and 578.85 cm². Carried-moment errors decrease from 708.67, 631.44 and 658.00 to 694.28, 617.05 and 641.40 cm². The contour response to the gravity discretization depends on the phase transport even at fixed accepted times. The production default remains the cell gravity scheme.

Reproduce with `python scripts/verify_hysing_moment_feedback.py "$FEATFLOW" --cpd 8 --start 2 --paired-phase --material-momentum --exact-disc --phase-curvature height_parabola --window-fluxes --compare-facet-gravity`. [Accepted times, independent contour errors and flux balances](artifacts/leg_hysing/breakup_facet_gravity.json)

At 16 cells per diameter the paired gravity runs took 58 steps. Facet gravity increased all three terminal contour errors for native PLIC and carried moments. The native PLIC rise-speed RMS moved from 6.817 to 6.740 mm/s and the carried-moment RMS moved from 6.576 to 6.599 mm/s. The coarse-grid improvement for carried moments does not persist on this refinement. [Per-grid results](artifacts/leg_hysing/breakup_facet_gravity.json)

At 32 cells per diameter, the four branches take 119 shared steps. Native PLIC with facet gravity gives 89.13, 183.89 and 97.24 cm² against TP2D, FreeLIFE and MooNMD, compared with 84.87, 181.35 and 98.74 cm² using cell gravity. Its speed RMS outside the published envelope increases from 1.885 to 2.065 mm/s. With carried moments, facet gravity increases all three contour errors and raises the speed RMS from 0.904 to 1.017 mm/s. [Three-grid gravity comparison](artifacts/leg_hysing/breakup_facet_gravity.json)

### Segment-length-weighted facet elevation

Set `plic_gravity_potential="length_weighted"` to integrate height along the two adjacent PLIC segments and divide by their combined physical length. This gives the centroid elevation of their union, including unequal segments on rectangular cells. A clipped straight-line regression exercises both face directions and both phase orientations. An additional regression uses two different segment slopes on a rectangular mesh.

In the independent finite-depth capillary–gravity release, the unstable mode 6 has analytic rate +5.321953 s⁻². On grids of 32, 64 and 128 cells across the box, segment weighting gives +4.841993, +5.171698 and +5.278076 s⁻². Equal segment weights give +4.822057, +5.168554 and +5.277577 s⁻². For mode 8 the two estimators differ by less than 0.000004 s⁻² at all three resolutions. The 128-cell segment-weighted result is −6.453382 s⁻² against −6.503459 s⁻² analytically. Reproduce using `python scripts/verify_hysing_interfacial_mode.py --cells 32 64 128 --modes 6 8 --right-angle-sidewalls --plic-gravity-potential length_weighted` and select the inverted height-fourth rows with gravity and capillarity. [Signed rates, geometry, material parameters and time steps](artifacts/leg_hysing/segment_weighted_wave_impulses.json)

The eight-cell breakup run compares cell gravity, equal-weight and length-weighted facets on the same accepted steps for each gas transport. For native PLIC, weighting by physical length reduces terminal contour errors from 641.81, 581.56 and 578.31 to 628.71, 574.99 and 557.62 cm² against TP2D, FreeLIFE and MooNMD. Cell gravity still gives lower contour errors on these steps. With carried moments the length-weighted variant raises all three errors against equal weighting. The respective speed RMS values for equal and length weighting are 36.053 and 35.956 mm/s with native PLIC and 39.255 and 39.817 mm/s with carried moments. Use `--compare-facet-gravity length_weighted` to repeat the six-way comparison. [Common times and per-branch errors](artifacts/leg_hysing/breakup_length_gravity.json)

At 16 cells per diameter all six branches reached 3 s in 58 common steps. The length-weighted native PLIC errors are 197.42, 238.82 and 185.86 cm², up from 195.38, 236.43 and 183.99 cm² with equal weights. With carried moments, weighting by length reduces those errors from 235.03, 279.53 and 183.97 to 228.83, 277.69 and 181.55 cm². Cell gravity gives smaller errors for both transports against every contour. The carried-moment speed RMS outside the reference envelope is 6.577 mm/s with cell gravity, 6.599 mm/s with equal weights and 6.546 mm/s with length weights. The maximum absolute gas-area drift among these six runs is below 1.8×10⁻¹³ m². [Terminal contours, velocity envelope and shared time history](artifacts/leg_hysing/breakup_length_gravity.json)

At 32 cells per diameter, all six branches reach 3 s in 119 common steps.
For native PLIC, segment weighting gives terminal area errors of 90.15,
184.07 and 97.91 cm² against TP2D, FreeLIFE and MooNMD, respectively.
Cell gravity gives 88.77, 184.65 and 97.85 cm². For carried moments,
segment weighting raises all three errors from 128.36, 205.83 and 101.02
to 132.71, 209.46 and 105.49 cm². Speed RMS outside the published envelope
increases from 1.890 to 2.122 mm/s for native PLIC and from 0.808 to
1.065 mm/s for carried moments. These are within-run comparisons on the
same accepted time grid. [Six branches on three grids](artifacts/leg_hysing/breakup_length_gravity.json)
