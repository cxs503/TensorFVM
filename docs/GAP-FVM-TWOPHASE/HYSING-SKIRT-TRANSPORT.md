# Hysing Case 2 skirt transport

At 32 cells per diameter, the simulated gas below 0.8125 m has almost completely crossed that height by 2.75 s. The 0.5 contour already misses some dispersed gas at 2.50 s. By 3 s the **integral of the gas fraction** below the cut is only 4.03 × 10⁻¹⁵ m². The corresponding digitized TP2D, FreeLIFE and MooNMD areas are 0.002086, 0.005311 and 0.002735 m². These reference areas use straight chords across the reported endpoint gaps. All areas are per unit depth. [Digitized geometry](artifacts/leg_hysing/hysing_shape_reference.json)

| Cells per diameter | Gas below 0.8125 m at 3 s (m²) | Portion in cells at least half gas (m²) | 0.5 contour minimum height (m) |
|---:|---:|---:|---:|
| 8 | 9.25 × 10⁻¹⁶ | 0 | 0.99471 |
| 16 | 0.003477 | 0.001030 | 0.76054 |
| 32 | 4.03 × 10⁻¹⁵ | 0 | 0.95120 |

The plane coincides with mesh faces at all three resolutions. The optional PLIC ledger records the gas flux through each face, the split compression term and the cell change from enforcing bounds. The cut-region budget subtracts cumulative upward flux from the initial gas area and adds both cell corrections. Its maximum residual at the recorded times is 2.76 × 10⁻¹⁵ m². At 32 cells per diameter, the cumulative sum of absolute **net per-step** cell corrections below the cut is 1.64 × 10⁻¹⁵ m². This places the discrepancy in the computed transport across the plane. Both the projected velocity and the reconstructed phase distribution enter that flux. [Time histories and reproduction commands](artifacts/leg_hysing/skirt_gas_inventory.json)

## Prescribed velocity and coupled flow

An independent shear test starts from a rectangular ribbon 1/32 m wide. A prescribed linear horizontal velocity shears it into a parallelogram in one second. Reversing the velocity restores the original rectangle after two seconds. The reference integrates each horizontal section analytically over the cell. At two cells across the initial ribbon, the relative L1 fraction error after stretching is 20.73% with Youngs normals and 7.46% with stencil-fitted ELVIRA normals. After reversal it is 33.11% and 18.58%. At four cells across the ribbon the stretching errors are 2.07% and 2.44%. At one cell across the ribbon both schemes exceed 98% return error. A separate clipped-plane control checks 42 slope and offset combinations and a noninteger translation in both sweep orders. [Analytic controls](artifacts/leg_hysing/skirt_reconstruction.json)

The coupled Hysing result depends on feedback through momentum. In the following 16-cell runs each passive copy starts from the same gas field and uses the exact clock and face velocities of the coupled run. The copy has no effect on the velocity. An identical-method replay at 8 cells per diameter reproduced the coupled field exactly at all 13 sampled times.

| Velocity supplied by | Reconstruction used to transport gas | Gas below cut at 3 s (m²) | Lowest 0.5 contour (m) |
|---|---|---:|---:|
| Youngs coupled run | Youngs | 0.003477 | 0.76054 |
| Youngs coupled run | ELVIRA, passive | 0.002664 | 0.72555 |
| ELVIRA coupled run | Youngs, passive | 0.004219 | 0.66517 |
| ELVIRA coupled run | ELVIRA | 0.003893 | 0.77960 |

ELVIRA recovers straight interface normals to roundoff in the clipped-plane control and passes the four 3 s unit-equivalence runs. Its coupled 16-cell result puts the lowest contour farther above the TP2D minimum of 0.59379 m. Youngs remains the default. The crossed runs motivate testing momentum transport at the gas–liquid density jump. [Paired field and replay data](artifacts/leg_hysing/skirt_reconstruction.json)

Integrating the initial disk over each Cartesian cell gives the analytic gas area π/16 m² on the 8- and 16-cell meshes. The 4 × 4 subcell initializer used above starts with 0.198242 and 0.197021 m², respectively. With integrated initialization the 16-cell final gas area below the cut is 0.003326 m² and the minimum contour height is 0.74321 m. At 8 cells per diameter the region again empties to roundoff. All four 3 s unit comparisons with integrated initialization pass. [Initialization control](artifacts/leg_hysing/skirt_gas_inventory.json)

## Momentum control for the next coupled milestone

A separate inviscid translating slab isolates transverse momentum advection. At signed Courant numbers ±0.25 the geometric phase flux gives the exact mixed-cell volumes. Assigning unit tangential speed to the dense slab and zero to the gas makes the exact tangential momentum density equal to the transported liquid fraction times liquid density. At density ratio 1000 the native first-order component predictor loses 4.683% of the slab’s transverse momentum in one step, with a 0.18731 local error relative to the pure-liquid momentum. The donor-velocity times PLIC mass-flux calculation reproduces the exact integral in this control. The result isolates a momentum discretization defect; the effect of coupling that flux back into the projected bubble run still requires a paired trajectory and skirt-area comparison. [Manufactured contact results](artifacts/leg_hysing/density_contact_momentum.json)

The coupled transport comparison now covers 8, 16 and 32 cells per diameter, with separate volume-flux and full-stress controls. [Momentum transport, shear traction and refinement](HYSING-MASS-MOMENTUM.md)
