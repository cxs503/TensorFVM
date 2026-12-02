# Dynamic capillary verification with a two-dimensional oscillating drop

The initial drop is an ellipse with semi-axes R exp(ε) and R exp(−ε), obtained by area-preserving stretching of exact circle/cell intersections. The two immiscible phases start at rest, with equal density 1 kg/m³, zero viscosity, zero gravity and surface tension 1 N/m. The nominal radius R is 0.125 m. The square is closed, with its width initially set to four drop diameters. The nonlinear calculation uses the standard PLIC mass-momentum and balanced capillary force.

## Independent period

For a small boundary perturbation of the form η cos(mθ), regular interior and decaying exterior potential flows have radial dependence rᵐ and r⁻ᵐ. The linear kinematic condition sets their normal velocities to the boundary speed. Their pressure-jump perturbation is −(ρᵢ + ρₒ) R η″/m. The linear surface-tension jump perturbation is σ(m² − 1)η/R². Equating these gives ω² = m(m² − 1)σ/[(ρᵢ + ρₒ)R³]. For m = 2 the unbounded, small-amplitude period is 0.160319 s. The box width and initial deformation are finite in the computation.

The observable Q = (Ixx − Iyy)/(Ixx + Iyy) uses liquid-fraction-weighted second moments of x and y relative to the instantaneous centroid. Linear theory predicts Q(t)/Q(0) = cos(ωt). Each result archives 24 equally spaced observations over one theoretical period. Zero crossings are interpolated from every solver step. A period is reported as twice the interval between crossings when exactly two occur. Additional or missing crossings are reported explicitly.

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
