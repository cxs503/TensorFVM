# Shear traction at a subcell interface

The Hysing full-stress operator computes shear at the vertices between four Cartesian cells. Averaging the inverse cell viscosities gives the correct traction for a planar material jump exactly on a grid line. Moving the jump by one quarter of a cell gives a peak force imbalance of 1.122 times the imposed unit traction after multiplying the discrete force density by the cell width, for a viscosity ratio of 100.

With `--plic-vertex`, each surrounding cell contributes the portion of its reconstructed liquid in the quadrant next to the vertex. Those four quadrants form the vertex dual rectangle. The operator evaluates the two-material harmonic viscosity at its integrated phase fraction. The same coefficient enters the two shear-force components and the viscous stability estimate. The shifted flat-layer residual falls below 5 × 10⁻¹² along both grid axes in the regression test. The stress matrix retains symmetry, dissipation and the explicit step bound in the rectangular variable-property matrix test.

The planar solution can also be rotated. At 15° and the same quarter-cell offset, the peak imbalance falls from 1.828 to 1.335. At 30° it falls from 1.688 to 1.520. At 45° both options give 0.939. The calculations use the same analytic constant shear stress and the same cell fractions. A residual of order one persists for these oblique interfaces.

## Coupled Case 2

| Vertex viscosity | 16 cells per diameter | 32 cells per diameter |
|---|---:|---:|
| Harmonic, maximum TP2D centroid error (m) | 0.00939 | 0.00743 |
| Harmonic, maximum TP2D speed error (m/s) | 0.00774 | 0.00347 |
| Harmonic, lowest 0.5 contour (m) | 0.71135 | 0.66385 |
| Harmonic, gas below 0.8125 m (m²) | 0.007486 | 0.001365 |

At 16 cells per diameter the PLIC vertex fraction reduces the maximum TP2D centroid discrepancy from 0.00939 to 0.00512 m. The maximum rise-speed discrepancy increases from 0.00774 to 0.01438 m/s, and the gas below the cut increases from 0.007486 to 0.010152 m². Both runs use PLIC mass transport, full stress and the same initialization. All four paired SI and bubble-unit runs for the reconstructed vertex option reach 3 s. [Full data and reproduction commands](artifacts/leg_hysing/vertex_shear_viscosity.json) · [Independent contour references](artifacts/leg_hysing/hysing_shape_reference.json)

The 32-cell harmonic run completes 11,871 steps. Its two small 0.5 contours each enclose only 3.34 × 10⁻⁷ m², compared with approximately 0.00104 m² for each TP2D fragment. The peak gas fraction below the cut is 0.5070, only slightly above the contour level. Its lowest point is within 0.07006 m of TP2D, while its two trailing gas cores are severely under-resolved. Of the 0.001365 m² of gas below the cut, 0.000248 m² is in cells with a gas majority. This distinguishes improving bulk trajectory from resolving the gas in the trailing fragments.

At 16 cells per diameter with the PLIC vertex fraction, the first two additional gas cores of at least one cell area appear between 2.60405 and 2.60519 s. The four-cell count stays at one. The maximum cut-region flux-budget residual over the recorded history is 2.06 × 10⁻¹⁵ m². The next refinement target is the fragment gas area and the viscosity-induced traction residual for oblique interfaces.

The continuation resolves the two normal stresses and the shared shear in an oblique two-material layer, then compares the opt-in models in the coupled bubble. [Oblique interface tractions](HYSING-OBLIQUE-STRESS.md)
