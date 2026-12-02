# Integrating position and velocity within PLIC cells

The Hysing centroid and rise-speed measurements can now integrate the gas part of each reconstructed cell. Pass `subcell_reconstruction="youngs"` or `"elvira"` to `bubble_metrics`. The default cell-centre measurement remains available for comparisons with earlier runs. Transport, momentum and pressure use the same fields in each observation.

On a unit square the PLIC first moment is the integral of position relative to the cell centre. Reflecting the unit normal into the positive quadrant reduces the geometry to a triangle or a trapezoid. The triangle centroid lies one third of the way along each intercept. For a trapezoid the occupied width along the major axis is linear in the transverse coordinate, so its first moments follow by integrating the width and its square. The reflected complement gives the moments of cells more than half full. Integration of vertical MAC velocity uses the difference between top and bottom face speeds times the vertical first moment. This represents a velocity linear in the vertical coordinate inside each cell.

## Disk and layer controls

The manufactured vertical velocity is 1 − 3y m/s with y in metres. Its exact gas average on a disk is its value at the centre. Cell fractions come from disk–rectangle intersection areas. Both disk centres are offset horizontally by +0.31 cells and vertically by −0.23 cells. The smaller disk has the area of the larger independently digitized TP2D satellite. The table gives Euclidean centroid errors in micrometres.

| Parent diameter in cells | Disk | Cell centres | Youngs moments | ELVIRA moments |
|---:|---|---:|---:|---:|
| 16 | Parent | 39.54 | 0.876 | 0.176 |
| 32 | Parent | 7.017 | 0.0823 | 0.0334 |
| 64 | Parent | 1.243 | 0.0182 | 0.00190 |
| 16 | Satellite (1.17 cells) | 574.6 | 657.6 | 1803.3 |
| 32 | Satellite (2.33 cells) | 131.8 | 74.49 | 52.15 |
| 64 | Satellite (4.67 cells) | 98.76 | 4.390 | 3.483 |

The 1.17-cell disk illustrates the effect of an uncertain normal. An exact integral on the reconstructed half-plane can still move the estimated centroid farther from the true centre. The planar regression independently checks an exactly integrated gas layer on rectangular cells, its linear velocity average, and triangle, trapezoid, pure-phase and reflected-complement moments. [16- and 32-cell measurements](artifacts/leg_hysing/subcell_observables.json) · [64-cell measurements](artifacts/leg_hysing/subcell_observables_64.json)

## Coupled Case 2 near 0.5 s

Samples use the nominal PLIC mass and momentum transport, full stress, harmonic vertex viscosity, divergence curvature and AMG pressure projection. Each observation is linearly interpolated between the two actual steps enclosing the published time. The 64-cell run resumed from its 0.47503663 s checkpoint. The command below can also reproduce these samples from rest.

| TP2D signed error | 16 cell-centre / Youngs | 32 cell-centre / Youngs | 64 cell-centre / Youngs |
|---|---:|---:|---:|
| Centroid at 0.493 s (m) | +0.000903 / +0.000919 | +0.000864 / +0.000865 | +0.000741 / +0.000741 |
| Rise speed at 0.498 s (m/s) | −0.001206 / −0.001160 | −0.001861 / −0.001838 | −0.002296 / −0.002287 |

At 64 cells the change in the speed measurement is +0.00000886 m/s compared with a discrepancy of −0.002296 m/s. The increase in speed error under refinement at this sample persists with either measurement. The velocity field and interface evolution therefore merit investigation beyond the choice of observation rule. The source also includes FreeLIFE and MooNMD at their own sample times. [Independent trajectory samples](artifacts/leg_hysing/hysing_trajectory_reference.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_subcell_observables.py
python scripts/verify_hysing_subcell_observables.py --cpd 64 --from-time .48 --end .5
```

## Time step and initial disk controls

On each of the 16- and 32-cell grids the entire calculation from rest was repeated with half and a quarter of the instantaneous stable step. The table uses the original cell-centre observable and the same TP2D samples.

| Cells per diameter | Stable-step factor | Height error at 0.493 s (m) | Speed error at 0.498 s (m/s) |
|---:|---:|---:|---:|
| 16 | 1 / ½ / ¼ | +0.000903 / +0.000947 / +0.000969 | −0.001206 / −0.001270 / −0.001303 |
| 32 | 1 / ½ / ¼ | +0.000864 / +0.000875 / +0.000881 | −0.001861 / −0.001877 / −0.001886 |

At 32 cells the second halving changes the rise speed by −0.00000844 m/s, roughly half the first change. Both changes increase the deficit. At 64 cells, keeping the nominal time step and integrating the initial disk exactly changes the Youngs-weighted speed error from −0.002287 to −0.002341 m/s. The published speeds are digitized to three decimal places; these smaller changes quantify sensitivity of the calculated fields. [Half steps](artifacts/leg_hysing/subcell_observables_halfstep.json) · [Quarter steps](artifacts/leg_hysing/subcell_observables_quarterstep.json) · [Integrated initial disk at 64 cells](artifacts/leg_hysing/subcell_observables_64_exact.json)

## Displacement and integrated speed during breakup

In a sealed box the change of the cell-centred vertical gas moment equals the sum of interior signed vertical gas transfers times the cell height, plus the first moment of the cell compression and bounds corrections. Impermeable walls eliminate boundary terms. For the standard Case 2 the five windows between 2.5 and 3 s close within 2.21×10⁻¹⁶ m³ per unit depth. This verifies the discrete transport accounting. The continuum kinematic comparison separately integrates the gas-weighted rising speed by the trapezoidal rule at every accepted time step.

| Cells per diameter | Observation | Centroid rise (m) | Rise minus speed integral (m) |
|---:|---|---:|---:|
| 16 | Cell centre | 0.110718 | +0.001901 |
| 16 | Youngs moments | 0.110977 | +0.002099 |
| 32 | Cell centre | 0.110468 | +0.000116 |
| 32 | Youngs moments | 0.110454 | +0.000083 |

The 32-cell subcell mismatch is 0.075% of the displacement over this window. Accurate total rise can coexist with a large satellite area deficit. A manufactured translating gas layer tests the moment budget, analytical centroid displacement and reported constant velocity independently. [Per-window transfers and speed integrals](artifacts/leg_hysing/late_centroid_transport.json)

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_subcell_observables.py --dt-factor .5
python scripts/verify_hysing_subcell_observables.py --dt-factor .25
python scripts/verify_hysing_subcell_observables.py --cpd 64 --from-time .48 --end .5 --exact-disc
python scripts/verify_hysing_centroid_transport.py
```

## Case 1 against two independent trajectories

Case 1 uses liquid and gas densities of 1000 and 100 kg/m³, dynamic viscosities of 10 and 1 Pa·s, surface tension of 24.5 N/m and gravity of 0.98 m/s². Compare the centroid and gas-averaged rise speed at every tabulated time through 3 s. The Hysing et al. (H) data contain 11 samples per observable and end near 2.75 s. Zahedi, Kronbichler and Kreiss (ZKR) contribute 33 positions and 44 speeds ending near 2.98 s. Each mean absolute error weights the samples of its own series equally. The table uses the cell-centre observable. The archive includes signed errors for Youngs and ELVIRA subcell integration and the two integration times bracketing every measurement. [Independent reference samples](artifacts/leg_hysing/hysing_trajectory_reference.json) · [Paired sample errors in SI units](artifacts/leg_hysing/case1_trajectory_errors.csv)

| Cells per diameter | Momentum scheme | H centroid MAE (m) | H speed MAE (m/s) | ZKR centroid MAE (m) | ZKR speed MAE (m/s) |
|---:|---|---:|---:|---:|---:|
| 8 | donor | 0.007553 | 0.011172 | 0.008065 | 0.008304 |
| 8 | fct | 0.006370 | 0.005574 | 0.006613 | 0.004595 |
| 16 | donor | 0.003342 | 0.005476 | 0.003463 | 0.003932 |
| 16 | fct | 0.002578 | 0.003076 | 0.002527 | 0.002878 |
| 32 | donor | 0.001323 | 0.001847 | 0.001070 | 0.001271 |
| 32 | fct | 0.000707 | 0.000484 | 0.000358 | 0.000935 |
| 64 | donor | 0.000771 | 0.000795 | 0.000849 | 0.000696 |
| 64 | fct | 0.000753 | 0.001027 | 0.000938 | 0.001139 |

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_subcell_observables.py --case 1 --cpd 8 16 32 64 --end 3
python scripts/verify_hysing_subcell_observables.py --case 1 --cpd 8 16 32 64 --end 3 --flux-corrected-momentum
python -m pytest -q tests/test_hysing_gate.py -k case_one_rise
~~~

## Installed solver interface

The Python package exports `make_hysing_solver` and `compare_hysing_trajectory` from `tensorfvm.twophase_gap`. The console command accepts either published case in SI units and the reference JSON from this report. It records the source, the SHA-256 of the exact input bytes, the physical sample times, the integration brackets and signed errors for the three spatial observation rules.

~~~sh
tensorfvm-hysing-trajectory docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json --case 1 --cpd 8 --end .5 --pressure amg --momentum plic_fct > case1.json
~~~

A clean wheel installation reproduced all 25 archived Case 1 samples through 0.5 s at 8 cells per diameter, including their integration brackets and signed errors. Substituting Case 2 in the same command produced 18 samples. The Jacobi pressure option runs with the standard solver dependencies. AMG uses the optional `tensorfvm[amg]` dependencies.

### Terminal rise velocity from accepted phase moments

At 3 s, measure the same accepted velocity field twice. The cell-centred average weights the mean of the two vertical face velocities by the gas fraction. The subcell integral adds each centered vertical gas moment times the top-minus-bottom face velocity, then divides by total gas fraction. For the moment solvers the input is the transported, repaired gas moment at the accepted step. Native PLIC uses its reconstructed cut. An analytic horizontal gas layer in an affine velocity field checks the weighting and its sign.

The published terminal velocities of TP2D, FreeLIFE and MooNMD are 216.815, 205.356 and 213.172 mm/s. The 8- and 16-cell runs use the paired LVIRA comparison and the 32-cell run uses the native PLIC/moment comparison. Each pair of measurements below comes from the same state.

| Cells per diameter | Transport | Cell-centred (mm/s) | Subcell (mm/s) |
|---:|---|---:|---:|
| 8 | Native PLIC | 184.916 | 185.715 |
| 8 | Transported moments | 167.128 | 167.451 |
| 16 | Native PLIC | 205.333 | 205.535 |
| 16 | Transported moments | 212.110 | 212.254 |
| 32 | Native PLIC | 219.686 | 219.754 |
| 32 | Transported moments | 216.625 | 216.713 |

At 16 cells the native result changes from just below the lowest published value to just inside the range. At 32 cells native PLIC remains above all three references and the transported-moment branch remains inside. Run the paired feedback driver with the controls recorded in the artifact and inspect `methods.*.terminal_rise_observations`. [Velocities, centroid heights and reference digests](artifacts/leg_hysing/accepted_subcell_observations.json)

For a liquid fraction field, `tensorfvm.vof_plic.reconstruct_gas_moments(alpha, method="height_clipped")` returns centered gas first moments in dimensionless cell coordinates, ordered x then y. The Hysing measurement API accepts the same method through `bubble_metrics(..., subcell_reconstruction="height_clipped")`. Both height methods fall back to Youngs PLIC in cells without a valid height stencil. A rectangular-grid regression integrates a linear MAC velocity beneath a parabolic gas surface and compares the reported volume times rise speed with independent Gauss quadrature.
