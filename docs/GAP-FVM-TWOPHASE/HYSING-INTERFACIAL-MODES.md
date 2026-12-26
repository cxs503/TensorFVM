# Gravity and capillary acceleration near the stability cutoff

In a sealed 1 m × 1 m box the initial interface is y = 0.5 + a cos(kx), with k = mπ per metre and ka = 0.04. Both layers have depth 0.5 m. Cell fractions integrate the graph over each cell, splitting at every horizontal face crossing. The study uses the Hysing Case 2 densities of 1000 and 1 kg/m³, gravity 0.98 m/s² and surface tension 1.96 N/m. Putting the denser fluid on top makes long waves unstable and short waves stable. This provides independent signed force targets in the materials used for the bubble.

For a small-displacement mode, solving Laplace's equation in each layer with zero normal flow at the lids gives velocity potentials proportional to cosh(k times distance from the lid). Matching normal velocity and the hydrostatic plus Young–Laplace pressure jump at the interface gives the initial coefficient

    η″ / η = [(ρtop − ρbottom) g k − σ k³]
             / [ρtop coth(k htop) + ρbottom coth(k hbottom)].

A positive value means initial amplification and a negative value means restoration. Inverted Case 2 crosses zero at k = 22.35 m⁻¹, between m = 6 and m = 8. The viscous stress at release is zero because the velocity field starts at rest. The impulse tests a force balance at release. [Rayleigh–Taylor instability reference](https://doi.org/10.1098/rspa.1950.0052) · [Case 2 material reference](https://doi.org/10.1002/fld.1934)

## Phase transport following a projected impulse

The solver takes one 0.0001 s step from rest. The phase-first scheme leaves the initial fraction field unchanged during this step. A separate PLIC sweep transports the initial phase with the projected velocity held fixed. Integrating its horizontal gas flux and cell corrections over each column gives the change in the signed cosine coefficient of interface height. Dividing this change by the initial coefficient and the square of the step gives the transported-height acceleration. The velocity entering this diagnostic has already accumulated one step of acceleration. The archive also gives a kinematic interpolation of v − u ∂η/∂x at the displaced graph and the velocity on the flat midplane. These observations have different finite-grid errors.

For m = 8 the linear reference is **−6.50346 s⁻²**. The entries below are the signed transported-height coefficient in s⁻². The known-curvature control inserts the analytical sinusoidal curvature at each MAC face with the same phase gradient and pressure projection.

| Cells per wavelength | Cells across box | Smoothed divergence | Three-column adaptive height | Five-column height | Known curvature |
|---:|---:|---:|---:|---:|---:|
| 8 | 32 | +6.704 | −4.458 | −6.152 | −9.605 |
| 16 | 64 | −0.798 | −5.402 | −5.907 | −7.484 |
| 32 | 128 | −4.923 | −5.877 | −6.015 | −6.730 |

On the 64-cell mesh, gravity alone gives kinematic coefficient +23.86 s⁻², and divergence curvature alone gives −23.28 s⁻². Their combination gives +0.585 s⁻² on the interpolated graph, while its flux diagnostic gives −0.798 s⁻². Five-column curvature gives −4.436 and −5.907 s⁻² respectively. Both five-column observations recover the restoring sign. The two measures and the known-curvature control show that curvature accuracy and the projection/transport representation both affect the comparison. At 128 cells reducing steepness from 0.04 to 0.02 changes the five-column flux result from −6.015 to −6.092 s⁻². For the unstable m = 6 the corresponding 128-cell result at steepness 0.04 is +5.467 s⁻² against +5.322 s⁻². [All modes, density orderings, force-isolation controls and signed errors](artifacts/leg_hysing/interfacial_mode_impulse.json)

## Finite-time inviscid release

Set both viscosities to zero for this dynamical test. Measure the signed cosine coefficient of the transported column height and normalize it by the measured initial coefficient. Linear theory predicts a cosh for the growing mode and a cosine for the restoring mode, with angular rate equal to the square root of the absolute coefficient above. The table gives amplitude ratios at 0.15 s with step size bounded by 0.001 s.

| Box cells | Mode | Linear theory | Smoothed divergence | Three-column height | Five-column height |
|---:|---:|---:|---:|---:|---:|
| 32 | 6 | 1.06047 | 1.09786 | 1.06039 | 1.05567 |
| 32 | 8 | 0.92772 | 1.07523 | 0.95479 | 0.93685 |
| 64 | 6 | 1.06047 | 1.07762 | 1.06732 | 1.06580 |
| 64 | 8 | 0.92772 | 0.99365 | 0.95359 | 0.94803 |
| 128 | 6 | 1.06047 | 1.06858 | 1.07115 | 1.07077 |
| 128 | 8 | 0.92772 | 0.95750 | 0.95695 | 0.95552 |

On the 32-cell mesh the m = 8 mode with smoothed divergence grows by 7.52% while the reference decays by 7.23%. Five-column heights give a 6.31% decay. At 64 cells the five-column signed ratio error is +0.02030. Halving the maximum time step changes its ratio from 0.94803 to 0.94790. Curvature convergence of the isolated smooth graph does not imply fourth-order convergence of the coupled motion. [Signed time histories, step counts and area drift](artifacts/leg_hysing/interfacial_mode_history.json)

## Fourth-order differentiation of cell-average heights

The optional `csf_curvature="height_fourth"` uses five adjacent columns if each spans one monotone interface of consistent orientation. On that stencil, the slope and second derivative include the correction for *cell-averaged* heights. Where only three columns qualify, the solver uses its existing three-column estimator. Where neither axis has a valid graph it uses smoothed divergence. The fourth-order statement applies to smooth, complete five-column stencils.

For a sinusoid at phase 0.137 rad the weighted interior RMS curvature error is 0.0004821, 0.00003076, 0.000002267 and 0.0000001382 m⁻¹ on 16, 32, 64 and 128 cells. The three-column values on the same meshes are 0.02247, 0.005649, 0.001646 and 0.000406 m⁻¹. A circular satellite of diameter 1.17–4.67 cells provides a separate resolution check. For the quarter-cell offset the two estimators have identical pressure jumps and peak speeds on all three meshes. At diameter 4.67 cells the pressure error is still +15.89%. Four 0.1 s SI and bubble-unit controls pass with maximum relative area drift below 6.0e-15. [Geometry, satellite and units controls](artifacts/leg_hysing/height_fourth_controls.json)

## Coupled Hysing release

Switch from divergence curvature to the three- or five-column estimator at the same 2.5 s checkpoint. The pressure solve uses AMG and the sampled initial disk, Youngs phase transport and PLIC mass momentum match the baseline. Columns give geometric skirt Jaccard at 3 s against the independent digitized shapes.

| Cells per initial diameter | Curvature | Height (m) | Rise speed (m/s) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | adaptive_height | 1.147188 | 0.220768 | 4 | < 1e-12 | 0.00194 | 0.05244 |
| 16 | height_fourth | 1.147163 | 0.220690 | 4 | < 1e-12 | 0.00198 | 0.05289 |
| 32 | adaptive_height | 1.145425 | 0.220466 | 0 | < 1e-12 | 0.02226 | 0.14932 |
| 32 | height_fourth | 1.145417 | 0.220446 | 0 | < 1e-12 | 0.02264 | 0.15419 |
| 64 | adaptive_height | 1.142057 | 0.219262 | 0 | < 1e-12 | < 1e-12 | < 1e-12 |
| 64 | height_fourth | 1.142052 | 0.219270 | 0 | < 1e-12 | < 1e-12 | < 1e-12 |

At 16 cells both branches retain four detached contours. At 32 cells both give a single main contour, with slightly larger FreeLIFE and MooNMD overlap for the five-column stencil. At 64 cells both give one main contour and geometric skirt Jaccard below 10⁻¹² against all three references. Switching curvature at 2.5 s therefore fails to recover the fine-grid skirt. At this switch time the baseline already contains less than two full cells of gas below the skirt cut. [Coupled endpoints, flux budgets and reference contours](artifacts/leg_hysing/coupled_height_curvature.json)

## Curvature during skirt retreat

Switch from divergence to five-column height curvature at 2.0 s, when the reference baseline still holds over 550 equivalent full cells of gas below the skirt cut on the 64-cell mesh. Both switch times keep the same integration schedule. The donor area measures gas in the paired boxes above the skirt cut at 2.5 s. The last three columns give terminal geometric skirt Jaccard. [Earlier switch and gas budgets](artifacts/leg_hysing/coupled_early_height_curvature.json) · [Baseline skirt retreat](HYSING-GEOMETRIC-OVERLAP.md)

| Cells per diameter | Switch (s) | Donor gas at 2.5 s (m²) | Terminal height (m) | Detached contours | TP2D | FreeLIFE | MooNMD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.0 | 0.0094216 | 1.146900 | 4 | < 1e-12 | 0.00888 | 0.12090 |
| 16 | 2.5 | 0.0094078 | 1.147163 | 4 | < 1e-12 | 0.00198 | 0.05289 |
| 32 | 2.0 | 0.0143928 | 1.144967 | 2 | 0.00001 | 0.03586 | 0.07427 |
| 32 | 2.5 | 0.0141679 | 1.145417 | 0 | < 1e-12 | 0.02264 | 0.15419 |
| 64 | 2.0 | 0.0162479 | 1.142417 | 0 | < 1e-12 | < 1e-12 | < 1e-12 |
| 64 | 2.5 | 0.0159500 | 1.142052 | 0 | < 1e-12 | < 1e-12 | < 1e-12 |

At 16 cells the earlier switch improves overlap with FreeLIFE and MooNMD while retaining four detached contours. At 32 cells it changes the detached count from zero to two. Each loop has area 0.00001226 m², about 1/68 of the larger TP2D satellite observed on this mesh. FreeLIFE overlap increases, while MooNMD overlap falls from 0.15419 to 0.07427. [Reference measured on the same grid](HYSING-SAMPLED-CONTOURS.md)

At 64 cells the earlier switch adds 0.0002979 m² of donor gas at 2.5 s. Both runs finish with zero detached contours and terminal skirt Jaccard below 10⁻¹² against each of the three references. The two-contour result on the 32-cell mesh does not persist on refinement.

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_interfacial_mode.py
python scripts/verify_interfacial_mode_history.py
python scripts/verify_interfacial_mode_history.py --cells 64 --modes 8 --max-step .0005
python scripts/verify_hysing_interfacial_mode.py --cells 64 128 --modes 8 --steepness .02
python scripts/verify_capillary_wave_geometry.py
python scripts/verify_hysing_fragment_equilibrium.py --cpd 16 32 64 --curvature adaptive_height height_fourth
# LETHE contains the reference contour revision 156cc051038a296fb16897f1a942c54d6b3b44ba.
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --late-curvature adaptive_height --geometric-overlap
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --late-curvature height_fourth --geometric-overlap
python scripts/verify_hysing_late_drainage.py "$LETHE" --cpd 16 32 64 --pressure-preconditioner amg --late-curvature height_fourth --curvature-start 2 --geometric-overlap
python scripts/verify_hysing_units.py --duration .1 --vof-scheme plic --mass-momentum --conservative-stress --harmonic-vertex --pressure-preconditioner amg --curvature height_fourth
```

The [sidewall and matched-density controls](HYSING-SIDEWALL-POTENTIAL.md) quantify the effect of right-angle contact and of the chosen gravitational interface elevation.
