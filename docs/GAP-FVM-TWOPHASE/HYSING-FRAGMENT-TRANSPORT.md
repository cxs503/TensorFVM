# Prescribed transport of digitized Hysing fragments

The initial field integrates each independent group's final polygons on the simulation grid. In the first test the field translates by (+0.125, +0.125) m in a periodic domain, then returns under reversed velocity. The Courant number in each direction is 0.25. At the turnaround the exact cell averages are an integer shift of the initial grid. The observation plane translates with the exact shape. The second test applies vertical shear v = 1.5(x − 0.5) for one second and then reverses it. At the turnaround the exact field comes from integrating the transformed polygon edges, and its skirt area uses the original horizontal cut. At the end of both tests the exact field is the initial field.

The unsplit translation method reconstructs each donor once and intersects its polygon with the up to four rectangular overlaps reaching receiving cells. This method accepts uniform signed displacements on a periodic mesh. It is a reference control for the influence of dimensional splitting. The coupled rising-bubble solver uses variable face velocities and its existing split transport.

The table gives the sum of absolute gas-fraction errors below 0.8125 m on return, divided by the exact gas area below that cut, at 32 cells per diameter. It measures spatial misplacement even when the integrated gas inventory is conserved. A value above 100% is possible because gas leaving one cell and entering another contributes twice to the absolute difference.

| Reference shape | Reconstruction | Split translation | Unsplit translation | Vertical shear |
|---|---|---:|---:|---:|
| TP2D | youngs | 28.0% | 26.9% | 33.3% |
| TP2D | elvira | 25.5% | 26.9% | 37.5% |
| FreeLIFE | youngs | 74.8% | 73.7% | 52.7% |
| FreeLIFE | elvira | 73.8% | 70.6% | 46.1% |
| MooNMD | youngs | 101.9% | 98.7% | 86.4% |
| MooNMD | elvira | 116.6% | 102.5% | 76.8% |

At 32 cells per diameter, the TP2D reference yields two sampled contours of 0.000839 and 0.000833 m². After split translation and reversal with Youngs, these measure 0.000798 and 0.000787 m². Under vertical shear and reversal they measure 0.000850 and 0.000845 m². Both retain a peak gas fraction of 1.0. These controls isolate prescribed advection. Deformation, fragment formation, capillarity and velocity feedback in the actual rising flow require separate measurements. [Per-stage controls, commands and reference sources](artifacts/leg_hysing/prescribed_fragment_transport.json) · [Matched-grid initial geometry](HYSING-SAMPLED-CONTOURS.md)

An area-preserving extension thins a satellite-sized disk to a known ellipse. [Ellipse transport and measured Hysing interface strain](HYSING-FRAGMENT-EXTENSION.md)
