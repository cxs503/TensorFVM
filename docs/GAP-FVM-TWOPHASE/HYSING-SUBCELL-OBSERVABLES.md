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
