# Tracking gas below the Hysing skirt cut on a frozen velocity step

This control starts at 2 s with the standard Case 2 PLIC field. Subdivide each cell into equal rectangles, intersect each rectangle with its gas half-plane, and place a material marker at the centroid of the intersection. Each marker carries that intersection's gas area per unit depth. Subdivision preserves the PLIC gas area and first moments. Markers follow the same step-start MAC velocities as the coupled phase transport. Only the solver's usual PLIC field feeds momentum and pressure.

Within each cell the horizontal velocity interpolates between its vertical faces and the vertical velocity between its horizontal faces. The interpolation has continuous normal velocity across faces and reproduces each cell's finite-volume divergence. Tangential velocities can jump across faces. The explicit midpoint rule advances material points within each frozen step. The test archive includes runs with finer spatial quadrature and temporal substeps. A planar extension with known trajectories independently checks the time integrator.

## Transport across a cut of known area

Translate a circular disk with the TP2D satellite area through a horizontal cut at constant velocity. The 33 observation displacements span one satellite diameter. A disk–rectangle intersection gives the exact area on the lower side at each displacement. Entries are the maximum absolute discrepancy as a percentage of disk area. Subdivision is the number of rectangles along each cell axis. These values include discretizing the initial curved contour in the given cells. [Independent reference and measurements](artifacts/leg_hysing/material_inventory_control.json)

| Parent diameter (cells) | 1 × 1 | 2 × 2 | 4 × 4 | 8 × 8 |
|---:|---:|---:|---:|---:|
| 16 | 2.0000 | 0.0319717 | — | 0.0319717 | 0.0319717 |
| 16 | 2.2509 | 0.0087135 | — | 0.0117915 | 0.0105431 |
| 16 | 2.4001 | 0.0082642 | — | 0.0100477 | 0.0094836 |
| 16 | 2.5000 | 0.0078437 | — | 0.0104663 | 0.0082683 |
| 16 | 2.7502 | 0.0073792 | — | 0.0106596 | 0.0080538 |
| 16 | 3.0000 | 0.0074862 | — | 0.0104040 | 0.0082181 |

## Coupled velocity history

The table gives gas area in m² below y = 0.8125 m. The marker columns use one midpoint step per solver step. The gas-weighted centroid and total gas area are retained in the archive. A thresholded marker count is sensitive to the spatial quadrature as discrete marker centroids cross the cut. [Coupled PLIC and marker inventories](artifacts/leg_hysing/passive_material_skirt.json)

| Cells per initial diameter | Time (s) | PLIC | 1 × 1 markers | 2 × 2 markers | 4 × 4 markers |
|---:|---:|---:|---:|---:|---:|
PENDING

At 16 cells and 3 s the 4 × 4 estimate is 0.000732 m² higher than PLIC. Refining from 2 × 2 to 4 × 4 changes the estimate by 0.002186 m². This spatial sensitivity exceeds the difference from PLIC and limits attribution of that difference to the transport scheme.

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_material_transport.py --inventory-control --cpd 16 32 64 --subdivisions 1 2 4 8
python scripts/verify_hysing_material_transport.py --cpd 16 --subdivisions 2 4 --substeps 1 2
python -m pytest -q tests/test_vof_plic_interface.py
```
