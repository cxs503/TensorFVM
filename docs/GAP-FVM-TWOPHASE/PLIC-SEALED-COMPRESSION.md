# Sealed-box PLIC under a change of units

Each Hysing material configuration is integrated twice on the same mesh. One run uses SI units and the other uses the bubble diameter, liquid density, and gravity velocity as scales. After conversion the discrete fields should agree at the same physical time. The verification driver records the first time the liquid-fraction difference reaches 1e-8, its zero-based row and column, and the two values at that cell.

Before the repair, at 16 cells per diameter, the first such cells were (8, 3) on step 11 in Case 1 and (6, 17) on step 22 in Case 2. Both had liquid fraction above 0.998. Smaller changes in a nearly pure cell can affect the normal reconstructed for the next sweep.

An analytic control isolates one source of sensitivity. A discrete stream function gives an exactly solenoidal velocity supported wholly inside a pure phase. Its horizontal and vertical divergences are individually nonzero. A sweep that transports only liquid volume changes the fraction of a full cell under this directional compression. Bounding and redistributing the intermediate field then perturbs cells even where the velocity vanishes.

The sealed projection now supplies the Weymouth–Yue directional compression term to PLIC. Both sweeps use the same initial indicator of whether the cell is at least half full. On a full cell the correction cancels the net full-volume flux; over both directions the compression contributions cancel for a solenoidal velocity. Each sweep's bounding operation uses the corresponding intermediate volume target. A separate reconstruction correction keeps vertical unit normals intact when solving the plane offset. Horizontal planar cuts have exact offsets of alpha and alpha−1 for the two unit normal orientations.

The benchmark checks maximum field discrepancy at every time step and relative gas volume drift in each representation. Published trajectory accuracy and mesh convergence require separate comparisons. The recorded before/after results and reproduction commands are in the [verification record](artifacts/leg_hysing/plic_sealed_compression.json).
