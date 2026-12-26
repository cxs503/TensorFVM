# Integrating passive material area across the skirt cut

The gas side of each reconstructed PLIC cell is clipped against its subcells and triangulated. Material vertices advance under the step-start MAC field. For each resulting triangle the fraction of its image below the horizontal cut is computed analytically, then multiplied by its original area. This conserves total material mass. The estimate assumes the map within each material triangle is affine during its deformation.

Two velocity interpolants receive the same MAC faces. The normal-linear interpolant has continuous normal velocity, cellwise finite-volume divergence and discontinuous tangential velocity. The second integrates the MAC face fluxes onto the grid vertices to obtain a streamfunction. A bicubic Hermite patch in each cell shares first derivatives at the vertices and uses zero tangential velocity on the horizontal lids. Its curl is continuous across cell boundaries, is divergence-free within each cell, and recovers integrated normal velocity across every face up to the original projection residual. Both interpolants keep the finite-volume flow calculation identical. [Implementation](../../scripts/hysing_mac_streamfunction.py) · [Point-marker method](HYSING-MATERIAL-TRANSPORT.md)

## Two tests with known gas areas

Under uniform translation, integrating triangle images gives the exact area of the translated PLIC polygons below the cut. Comparing with an independently integrated circular disk leaves maximum errors of 3.874%, 0.619% and 0.069% of the disk area at 16, 32 and 64 cells per parent diameter. The errors agree across 1, 2 and 4 subdivisions per cell axis to roundoff. In comparison, classifying 4 × 4 point markers gives errors of 13.03%, 6.53% and 3.30%.

Under rigid rotation, the centre of the same satellite-sized disk describes a circle of radius 0.05 m in a 0.5 m square. The angular speed is 1 rad/s throughout the exact orbit. A compactly supported streamfunction imposes stationary walls. The centroid and the gas area below the horizontal midline are known throughout one full orbit. The table gives maxima across 33 observations with four subcells per cell axis. [Translation and rotation histories](artifacts/leg_hysing/material_elements.json)

| Cells per parent diameter | Cut-area error, normal linear / bicubic curl (% of disk) | Centroid error, normal linear / bicubic curl (mm) |
|---:|---:|---:|
| 16 | 24.311 / 0.465 | 8.267 / 0.559 |
| 32 | 3.567 / 0.291 | 1.011 / 0.047 |
| 64 | 0.492 / 0.033 | 0.138 / 0.006 |

## Case 2 gas remaining below 0.8125 m at 3 s

Each run starts with the standard 2 s gas field. Inversion is the fraction of initial gas mass carried by triangles with reversed or zero signed area at observation. Distortion is the sum of absolute differences between current signed areas and initial areas divided by total initial area. These diagnostics measure how well the triangles resolve the deformed material. [Terminal inventories and deformation diagnostics](artifacts/leg_hysing/material_elements.json)

| Cells per diameter | Velocity | Subdivisions per axis | Material skirt (m²) | Inverted mass | Distortion |
|---:|---|---:|---:|---:|---:|
| 16 | normal linear | 1 | 0.0053763 | 20.91% | 3.662 |
| 16 | normal linear | 2 | 0.0053847 | 19.23% | 5.234 |
| 16 | normal linear | 4 | 0.0074790 | 17.41% | 6.695 |
| 16 | bicubic curl | 1 | 0.0065986 | 24.12% | 4.253 |
| 16 | bicubic curl | 2 | 0.0059517 | 18.52% | 5.048 |
| 16 | bicubic curl | 4 | 0.0061880 | 15.03% | 6.739 |
| 32 | normal linear | 1 | 0.0024410 | 13.32% | 3.022 |
| 32 | normal linear | 2 | 0.0019651 | 11.27% | 4.047 |
| 32 | normal linear | 4 | 0.0019700 | 11.90% | 8.107 |
| 32 | bicubic curl | 1 | 0.0022085 | 11.09% | 2.245 |
| 32 | bicubic curl | 2 | 0.0019027 | 8.57% | 2.989 |
| 32 | bicubic curl | 4 | 0.0018462 | 6.71% | 4.896 |

At 16 cells the coupled PLIC field retains 0.0074862 m². With four subdivisions per axis, 15–17% of the initial gas mass lies in inverted elements for the two interpolants. The bicubic velocity recovers MAC face means within 4.3 × 10⁻¹² m/s. Reproducing the integrated flux and the rigid orbit does not resolve the strongly distorted material triangles in the bubble flow.

At 32 cells the four-subdivision result leaves 0.0019700 m² below the cut with normal-linear velocities and 0.0018462 m² with continuous velocity. The PLIC value is 0.0013650 m². Continuous velocity reduces the inverted material mass share from 11.90% to 6.71%, leaving significant element distortion.

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_material_transport.py --triangles --inventory-control --cpd 16 32 64 --subdivisions 1 2 4
python scripts/verify_hysing_material_rotation.py --cpd 16 32 64 --subdivisions 1 2 4
python scripts/verify_hysing_material_transport.py --triangles --cpd 16 32 --subdivisions 1 2 4 --substeps 1
python scripts/verify_hysing_material_transport.py --triangles --smooth-velocity --cpd 16 32 --subdivisions 1 2 4 --substeps 1
python -m pytest -q tests/test_vof_plic_interface.py
```
