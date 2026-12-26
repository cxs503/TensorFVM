# Hysing final interface length and circularity

At 3 s the digitized Case 2 contours give different total interface lengths. TP2D gives 2.26258 m, FreeLIFE 3.39004 m and MooNMD 3.07326 m. All trace lengths include the straight chord that closes the digitized endpoint gap. The equal-area perimeter of the initial 0.5 m diameter bubble is π/2 m. Dividing by each measured length gives endpoint circularities of 0.69425, 0.46336 and 0.51112 respectively. These observations are specific to the final time. A time minimum requires a time history of the interface. [Reference and per-trace measurements](artifacts/leg_hysing/hysing_shape_reference.json)

The calculation retains every component of the raw liquid-fraction 0.5 contour, sums segment lengths in SI units, and uses the integrated gas area for the equal-area perimeter. An open numerical contour leaves the bubble circularity undefined. Tests exercise an exact closed diamond on a rectangular grid, an open trace and two digitized polygons. The legacy time-series diagnostic has a separate smoothing convention.

| Calculation | Case | Cells per diameter | Total contour length (m) | Final circularity |
|---|---:|---:|---:|---:|
| Component upwind | 1 | 16 | 1.70422 | 0.92329 |
| PLIC mass and harmonic full stress | 1 | 16 | 1.70836 | 0.92105 |
| PLIC mass and harmonic full stress | 1 | 32 | 1.71187 | 0.91844 |
| Component upwind | 2 | 16 | 2.15234 | 0.73106 |
| PLIC mass and harmonic full stress | 2 | 16 | 2.35052 | 0.66942 |
| PLIC mass and component diffusion | 2 | 32 | 2.75053 | 0.57162 |

With harmonic full stress, the additional Case 1 ZKR trajectory has 33 centroid and 44 rise-speed samples. Refining from 16 to 32 cells per diameter reduces the maximum centroid discrepancy from 0.01089 to 0.00225 m and the maximum rise-speed discrepancy from 0.00989 to 0.00347 m/s. The Hysing series at the same two resolutions gives 0.01040 and 0.00305 m, and 0.00910 and 0.00271 m/s. [Pinned trajectory samples](artifacts/leg_hysing/hysing_trajectory_reference.json)

The reference digitization also affects perimeter. Retaining every other point and both endpoints on each trace shifts Case 1 ZKR circularity from 0.87139 to 0.91524. The three corresponding Case 2 estimates are 0.69877, 0.47529 and 0.51604. Thinning is a sensitivity check. The original coordinates, including their endpoint gaps, define the reported comparison. [Coupled measurements and reproduction commands](artifacts/leg_hysing/final_contour_lengths.json)
