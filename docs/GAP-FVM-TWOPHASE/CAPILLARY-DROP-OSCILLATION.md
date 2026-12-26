# Dynamic capillary verification with a two-dimensional oscillating drop

The initial drop is an ellipse with semi-axes R exp(ε) and R exp(−ε), obtained by area-preserving stretching of exact circle/cell intersections. The two immiscible phases start at rest, with equal density 1 kg/m³, zero viscosity, zero gravity and surface tension 1 N/m. The nominal radius R is 0.125 m. The square is closed, with its width initially set to four drop diameters. The nonlinear calculation uses the standard PLIC mass-momentum and balanced capillary force.

## Independent period

For a small boundary perturbation of the form η cos(mθ), regular interior and decaying exterior potential flows have radial dependence rᵐ and r⁻ᵐ. The linear kinematic condition sets their normal velocities to the boundary speed. Their pressure-jump perturbation is −(ρᵢ + ρₒ) R η″/m. The linear surface-tension jump perturbation is σ(m² − 1)η/R². Equating these gives ω² = m(m² − 1)σ/[(ρᵢ + ρₒ)R³]. For m = 2 the unbounded, small-amplitude period is 0.160319 s. The box width and initial deformation are finite in the computation.

The observable Q = (Ixx − Iyy)/(Ixx + Iyy) uses liquid-fraction-weighted second moments of x and y relative to the instantaneous centroid. Linear theory predicts Q(t)/Q(0) = cos(ωt). Each result archives 24 equally spaced observations over one theoretical period. Zero crossings are interpolated from every solver step. A period is reported as twice the interval between crossings when exactly two occur. Additional or missing crossings are reported explicitly.

[Independent estimate of the aligned and diagonal modes’ exterior inertia in the sealed square](CAPILLARY-SQUARE-ADDED-MASS.md)

## Curvature selection

The optional `height_facet` model uses the existing adaptive height estimate wherever three adjacent columns define a common monotone phase-spanning graph. At unresolved caps and other locations where a graph is unavailable, it uses the PLIC facet fit. This selection uses the instantaneous volume fractions. For the small static Hysing satellite 2.33 cells across, both centre placements retain pressure jump errors below 3%. For smooth oscillations the graph can supply the curvature over much of the resolved interface.

| Cells across diameter | Divergence period error | Adaptive height period error | Facet period error | Height with facet fallback period error |
|---:|---:|---:|---:|---:|
| 8 | +26.67% | 1 crossing | +23.00% | 1 crossing |
| 16 | +7.49% | +3.14% | 4 crossings | +4.33% |
| 24 | +4.48% | +3.50% | 1 crossing | +2.82% |

The primary grid series uses ε = 0.04. At 24 cells the RMS discrepancies in normalized Q over all 24 samples are 0.139, 0.097, 0.460 and 0.100, in table order. At 8 cells the graph-based methods miss a crossing during the reference period. The facet method gives a good static pressure jump on a small circle while producing extra sign changes on a moving 16-cell drop. The dynamic benchmark measures this independent failure. [Static capillary verification](HYSING-FACET-NORMAL.md)

At 16 cells and ε = 0.02 the combined method gives two crossings and +4.10% period error. Increasing box width to six diameters at ε = 0.04 gives +4.22%. The pure facet method has one and four crossings respectively. On both sampled smooth waves the combined method reproduces the adaptive-height RMS errors at every tested mesh. On the 4.67-cell static satellite its centred and shifted pressure errors are +1.91% and −0.77%.

In coupled Hysing Case 2 at 16 parent-bubble cells the combined option gives TP2D maximum centroid and speed discrepancies of 0.00999 m and 0.00546 m/s. The 3 s skirt inventory, 0.006622 m², exceeds each independent reference. Both Hysing cases on the 8- and 16-cell grids pass the paired SI/bubble-unit checks through 3 s. The combined method remains optional. [Quadrupole time series, exact reference period, Hysing trajectories and unit checks](artifacts/leg_hysing/capillary_drop_oscillation.json)

At 32 cells per parent bubble diameter the combined model leaves 0.001514 m² below the cut, 27.4% below the TP2D area. Its satellites enclose 0.0000832 and 0.0000821 m², about 10% of the corresponding matched-grid TP2D contours. The pure facet model reaches about 30%. Maximum centroid and speed discrepancies with the combined model are 0.01095 m and 0.00516 m/s. Its improvement on the independent oscillation period does not carry over to satellite area at this resolution. [Matched-grid comparison and reference limitations](HYSING-FACET-NORMAL.md)

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_drop_oscillation.py --cpd 8 16 24 --curvature divergence adaptive_height facet_normal height_facet
python scripts/verify_capillary_drop_oscillation.py --cpd 16 --deformation .02 --curvature facet_normal height_facet
python scripts/verify_capillary_drop_oscillation.py --cpd 16 --box-diameters 6 --curvature facet_normal height_facet
python scripts/verify_capillary_wave_geometry.py
python scripts/verify_hysing_fragment_equilibrium.py --curvature height_facet
python scripts/compare_hysing_trajectory.py --cpd 8 16 32 --cases 2 --shape --mass-momentum --conservative-stress --harmonic-vertex --curvature height_facet
python scripts/verify_hysing_units.py --duration 3 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --curvature height_facet
```

The atmospheric free-surface wave provides a separate finite-depth dispersion check. [Gravity-wave, bubble-rise and dam-break observables](VOF-BENCHMARK-OBSERVABLES.md)

## Rotating the mode relative to the grid

Use the same sealed box, equal densities and inviscid height/facet method with ε = 0.04. Rotate the area-preserving ellipse through θ. Analytic disk/edge intersections give its cell fractions. Independent vertical-chord quadrature checks tilted mixed cells. From the reconstructed PLIC covariance C, project the vector (Cxx − Cyy, 2Cxy)/tr(C) onto (cos 2θ, sin 2θ) and its perpendicular. The continuum ellipse starts at Q∥ = tanh(2ε) = 0.079830 and Q⊥ = 0. Normalise both time series by the measured initial Q∥. The infinite-domain, linear two-fluid reference gives T = 0.160319 s and Q∥(t)/Q∥(0) = cos(2πt/T). Report a period only for two crossings in the reference window.

| Cells/diameter | θ (°) | Initial Q∥ | Crossings | Period error | Aligned RMS error | Peak sampled abs(Q⊥/Q∥₀) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 0.079695 | 1 | unresolved | 0.5387 | 5.9843e-15 |
| 8 | 22.5 | 0.079784 | 2 | +30.29% | 0.5625 | 0.28149 |
| 8 | 45 | 0.079721 | 1 | unresolved | 0.8103 | 0.0027493 |
| 16 | 0 | 0.079819 | 2 | +4.35% | 0.1430 | 2.574e-14 |
| 16 | 22.5 | 0.079838 | 2 | +5.90% | 0.1310 | 0.11154 |
| 16 | 45 | 0.079817 | 2 | +9.09% | 0.1694 | 0.0002779 |

At 16 cells the period is long at every orientation and the diagonal error is largest. The 22.5° run exhibits the strongest transverse response at both resolutions. The sealed square, discretisation and finite deformation can all affect this comparison with unbounded linear theory. The results quantify directional sensitivity of the capillary model used in the Hysing studies. Rising-bubble trajectory and satellite area require separate coupled comparisons.

[Two-component histories and zero crossings](artifacts/leg_hysing/rotated_capillary_modes.json)

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_drop_oscillation.py --cpd 8 16 --curvature height_facet --angle-deg 0 22.5 45 > /tmp/modes.json
python scripts/check_rotated_capillary_modes.py /tmp/modes.json
python -m pytest -q tests/test_rotated_ellipse_geometry.py
```

## Separate grid refinement from wall distance

Starting with 16 cells per diameter in a sealed square four diameters wide, change one setting at a time. Use 24 cells per diameter at fixed width, or keep 16 cells per diameter and expand the width to six diameters. Use the same surface tension, densities, deformation, directional moment observable and stability policy. Spatial refinement also changes the stable time step. The reference is the small-amplitude unbounded two-fluid mode.

| Cells / diameter | Width / diameter | Angle (°) | Crossings | Period error | Aligned RMS discrepancy | Peak normalised transverse magnitude |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 0 | 2 | +4.352% | 0.1430 | 2.574e-14 |
| 16 | 4 | 22.5 | 2 | +5.897% | 0.1310 | 0.11154 |
| 16 | 4 | 45 | 2 | +9.090% | 0.1694 | 0.0002779 |
| 24 | 4 | 0 | 2 | +2.811% | 0.0991 | 1.7483e-14 |
| 24 | 4 | 22.5 | 2 | +5.361% | 0.1191 | 0.030109 |
| 24 | 4 | 45 | 2 | +3.121% | 0.0888 | 6.6995e-05 |
| 16 | 6 | 0 | 2 | +4.243% | 0.1405 | 6.6648e-15 |
| 16 | 6 | 22.5 | 2 | +5.746% | 0.1274 | 0.11315 |
| 16 | 6 | 45 | 2 | +8.900% | 0.1653 | 0.00035857 |

Each aligned RMS uses the 24 sampled phases of one analytic period. The transverse maximum uses the same phases. Comparison with the 16-cell four-diameter control separates domain width sensitivity from the joint mesh/time refinement; these checks do not measure a spatial convergence order.

[Additional mesh and domain histories](artifacts/leg_hysing/rotated_capillary_controls.json) · [Original four-diameter controls](artifacts/leg_hysing/rotated_capillary_modes.json)

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_drop_oscillation.py --cpd 24 --curvature height_facet --angle-deg 0 22.5 45 > /tmp/drop24.json
python scripts/verify_capillary_drop_oscillation.py --cpd 16 --box-diameters 6 --curvature height_facet --angle-deg 0 22.5 45 > /tmp/dropwide.json
python scripts/check_rotated_capillary_modes.py /tmp/drop24.json /tmp/dropwide.json --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rotated_capillary_controls.json
```

## Parabolic fallback used in the coupled Hysing studies

Run the same rotated dynamic test with the height/parabolic curvature option used in the coupled material-transport calculations. Hold density, viscosity, gravity, surface tension, geometry, initial data and stability policy fixed. Match all six cases by box width, cell count and orientation against the height/facet control. Signed period errors use the same unbounded linear period.

| Cells/diameter | Angle (°) | Fallback | Crossings | Period error | Main-mode RMS | Transverse peak |
|---:|---:|---|---:|---:|---:|---:|
| 16 | 0 | height_facet | 2 | +4.352% | 0.14297 | 2.574e-14 |
| 16 | 0 | height_parabola | 2 | +5.519% | 0.14071 | 1.3715e-14 |
| 16 | 22.5 | height_facet | 2 | +5.897% | 0.13102 | 0.11154 |
| 16 | 22.5 | height_parabola | 2 | +3.615% | 0.10250 | 0.075273 |
| 16 | 45 | height_facet | 2 | +9.090% | 0.16939 | 0.0002779 |
| 16 | 45 | height_parabola | 2 | +3.482% | 0.09027 | 0.00011701 |
| 24 | 0 | height_facet | 2 | +2.811% | 0.09911 | 1.7483e-14 |
| 24 | 0 | height_parabola | 2 | +3.477% | 0.09276 | 2.3117e-14 |
| 24 | 22.5 | height_facet | 2 | +5.361% | 0.11907 | 0.030109 |
| 24 | 22.5 | height_parabola | 2 | +3.217% | 0.08825 | 0.026744 |
| 24 | 45 | height_facet | 2 | +3.121% | 0.08875 | 6.6995e-05 |
| 24 | 45 | height_parabola | 2 | +2.715% | 0.08364 | 9.9355e-06 |

[Complete two-component histories](artifacts/leg_hysing/rotated_capillary_parabola.json). This diagnostic isolates curvature in an equal-density, inviscid, gravity-free model. Physical Hysing material cases require their own coupled comparisons.

```sh
export PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_capillary_drop_oscillation.py --cpd 16 24 --curvature height_parabola --angle-deg 0 22.5 45 > /tmp/rotated-parabola.json
python scripts/check_rotated_capillary_modes.py /tmp/rotated-parabola.json --archive docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rotated_capillary_parabola.json
```
