# Extensional thinning of a satellite-sized gas disk

The disk has the area of the larger TP2D Case 2 satellite, 0.001044 m². Planar extension doubles its horizontal semi-axis while halving the vertical semi-axis in ln(2) seconds. Two doublings give a 4:1 horizontal stretch and a 16:1 ellipse aspect ratio. The velocity then reverses and returns the disk to its initial shape. Exact ellipse fractions follow by transforming each rectangular observation cell back to a rectangle on the initial disk, then integrating the disk–rectangle intersection. A fractional-cell offset of (+0.23, −0.31) avoids enforcing reflection symmetry through the grid. [Independent satellite measurement](HYSING-SAMPLED-CONTOURS.md) · [Areas, peak fractions, contours and errors](artifacts/leg_hysing/fragment_extension.json)

The split solver uses the MAC curl of a streamfunction. In the central region its velocity is (x−cx, −(y−cy)) per second. Outside that region a smooth taper imposes impermeable walls. The entire exact ellipse stays inside the affine region. An alternative geometric control, `extend_plic`, applies the prescribed affine flow map to donor facets in one operation per time step. It partitions receiving cells at transformed donor edges and integrates each overlapping rectangle against the original PLIC cut. Its exterior is pure liquid in this experiment. The control accepts any positive finite stretch with a finite reciprocal, on rectangular grids, and also supports a specified incoming liquid fraction. It applies to prescribed planar extension.

## Cell-average shape error

Entries give integrated absolute gas-fraction error divided by disk area. The two entries in each cell are Youngs / ELVIRA reconstruction, evaluated at maximum stretch. Both transport methods first use the same step schedule, with peak split Courant number at most 0.35. The last column uses one exact affine map per doubling. It reduces the number of times the interface is reconstructed.

| Cells per initial parent diameter | Minor ellipse diameter (cells) | Split | Affine, matched steps | Affine, one step per doubling |
|---:|---:|---:|---:|---:|
| 16 | 0.29 | 0.943 / 0.832 | 0.942 / 0.794 | 0.640 / 0.355 |
| 32 | 0.58 | 0.617 / 0.318 | 0.602 / 0.299 | 0.118 / 0.104 |
| 64 | 1.17 | 0.134 / 0.098 | 0.131 / 0.092 | 0.016 / 0.024 |
| 128 | 2.33 | 0.028 / 0.021 | 0.028 / 0.022 | 0.004 / 0.004 |

At 32 cells per parent diameter the reference ellipse has one observed loop. Both matched-step Youngs runs split it into two observed loops. Their ELVIRA counterparts retain one. At 16 cells even the exact ellipse cell averages have no 0.5 contour at maximum stretch, despite the gas occupying a single connected physical region. At 128 cells the matched-step ELVIRA return errors are 0.0401 for split transport and 0.0396 for affine remapping. The one-step-per-doubling return error is 0.0112. These differences isolate the sensitivity of an imposed deformation to repeated reconstruction. They do not estimate the strain history of an individual Hysing fragment.

## Local deformation on the simulated interface

At each observation time, take the symmetric velocity gradient D on the MAC grid and the unit tangent t of each reconstructed gas–liquid segment. The instantaneous length growth rate per unit length is t·D·t. The table averages this quantity with physical facet lengths as weights. A negative value indicates net tangential shortening among the selected segments in a fixed region. The gas can cross the edges of either region between samples. Thus these rates cannot be integrated as if they followed the same material segments.

Normal derivatives come directly from opposing faces. Cross derivatives are averaged from the four surrounding shear vertices. The table includes cells carrying at least 1% of both phases. The artifact also gives the 0.1% and 5% cutoffs, positive and negative contributions, and regional gas areas. Very small traces of gas can otherwise contribute full-cell segment lengths when one side of the cut is nearly parallel to a grid face. [Coupled measurements](artifacts/leg_hysing/coupled_interface_strain.json) · [Donor-box geometry](HYSING-DONOR-BAND.md)

| Parent diameter (cells) | Time (s) | Donor facet length (m) | Donor rate (s⁻¹) | Skirt facet length (m) | Skirt rate (s⁻¹) |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.0000 | 0.2499 | +1.952 | 1.0146 | -0.768 |
| 16 | 2.2509 | 0.2946 | -0.975 | 0.7424 | +0.096 |
| 16 | 2.4001 | 0.4256 | -2.137 | 0.7223 | +0.798 |
| 16 | 2.5000 | 0.5273 | -2.225 | 0.7370 | +0.506 |
| 32 | 2.0000 | 0.2554 | +1.608 | 0.9983 | -1.054 |
| 32 | 2.2501 | 0.2493 | +1.768 | 0.7001 | -4.442 |
| 32 | 2.4001 | 0.4222 | -4.198 | 0.4025 | -1.326 |
| 32 | 2.5000 | 0.4140 | -4.352 | 0.3883 | -1.640 |
| 64 | 2.0000 | 0.2579 | +1.720 | 0.9953 | -1.593 |
| 64 | 2.2500 | 0.2547 | +1.283 | 0.5331 | -5.126 |
| 64 | 2.4000 | 0.3650 | -0.162 | 0.2184 | -7.952 |
| 64 | 2.5000 | 0.4007 | -5.176 | 0.1074 | -0.664 |

At 32 and 64 cells, the selected donor interfaces stretch through 2.25 s and shorten by 2.4 s. At 2.4 s the skirt shortening rate changes from −1.33 s⁻¹ on the 32-cell mesh to −7.95 s⁻¹ on the 64-cell mesh. The 16-cell skirt is stretching at this time. These samples show sensitivity to spatial resolution during the retreat.

Passive area-weighted markers also measure gas exiting this fixed skirt on the actual velocity history. [Material transport and spatial quadrature controls](HYSING-MATERIAL-TRANSPORT.md)

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_fragment_extension.py
python scripts/verify_hysing_fragment_extension.py --remap
python scripts/verify_hysing_fragment_extension.py --remap --steps-per-doubling 1
python scripts/verify_hysing_interface_strain.py --cpd 16 32 64
python -m pytest -q tests/test_vof_plic_interface.py
```
