# Tracking gas below the Hysing skirt cut on a frozen velocity step

This control starts at 2 s with the standard Case 2 PLIC field. Subdivide each cell into equal rectangles, intersect each rectangle with its gas half-plane, and place a material marker at the centroid of the intersection. Each marker carries that intersection's gas area per unit depth. Subdivision preserves the PLIC gas area and first moments. Markers follow the same step-start MAC velocities as the coupled phase transport. Only the solver's usual PLIC field feeds momentum and pressure.

Within each cell the horizontal velocity interpolates between its vertical faces and the vertical velocity between its horizontal faces. The interpolation has continuous normal velocity across faces and reproduces each cell's finite-volume divergence. Tangential velocities can jump across faces. The explicit midpoint rule advances material points within each frozen step. The test archive includes runs with finer spatial quadrature and temporal substeps. A planar extension with known trajectories independently checks the time integrator.

## Transport across a cut of known area

Translate a circular disk with the TP2D satellite area through a horizontal cut at constant velocity. The 33 observation displacements span one satellite diameter. A disk–rectangle intersection gives the exact area on the lower side at each displacement. Entries are the maximum absolute discrepancy as a percentage of disk area. Subdivision is the number of rectangles along each cell axis. These values include discretizing the initial curved contour in the given cells. [Independent reference and measurements](artifacts/leg_hysing/material_inventory_control.json)

| Parent diameter (cells) | 1 × 1 | 2 × 2 | 4 × 4 | 8 × 8 |
|---:|---:|---:|---:|---:|
| 16 | 45.20% | 24.80% | 13.03% | 8.38% |
| 32 | 21.65% | 11.24% | 6.53% | 3.97% |
| 64 | 12.59% | 6.05% | 3.30% | 1.72% |

## Coupled velocity history

The table gives gas area in m² below y = 0.8125 m. The marker columns use one midpoint step per solver step. The gas-weighted centroid and total gas area are retained in the archive. A thresholded marker count is sensitive to the spatial quadrature as discrete marker centroids cross the cut. [Coupled PLIC and marker inventories](artifacts/leg_hysing/passive_material_skirt.json)

| Cells per initial diameter | Time (s) | PLIC | 1 × 1 markers | 2 × 2 markers | 4 × 4 markers |
|---:|---:|---:|---:|---:|---:|
| 16 | 2.0000 | 0.0319717 | — | 0.0319717 | 0.0319717 |
| 16 | 2.2509 | 0.0087135 | — | 0.0117915 | 0.0105431 |
| 16 | 2.4001 | 0.0082642 | — | 0.0100477 | 0.0094836 |
| 16 | 2.5000 | 0.0078437 | — | 0.0104663 | 0.0082683 |
| 16 | 2.7502 | 0.0073792 | — | 0.0106596 | 0.0080538 |
| 16 | 3.0000 | 0.0074862 | — | 0.0104040 | 0.0082181 |
| 32 | 2.0000 | 0.0331908 | — | 0.0331908 | 0.0331908 |
| 32 | 2.2501 | 0.0079515 | — | 0.0079538 | 0.0080681 |
| 32 | 2.4001 | 0.0012258 | — | 0.0022510 | 0.0023529 |
| 32 | 2.5000 | 0.0011542 | — | 0.0020169 | 0.0020867 |
| 32 | 2.7502 | 0.0012061 | — | 0.0020444 | 0.0021271 |
| 32 | 3.0000 | 0.0013650 | — | 0.0020444 | 0.0021531 |
| 64 | 2.0000 | 0.0338487 | 0.0338487 | 0.0338487 | — |
| 64 | 2.2500 | 0.0085489 | 0.0087637 | 0.0084801 | — |
| 64 | 2.4000 | 0.0008413 | 0.0007036 | 0.0009784 | — |
| 64 | 2.5000 | 0.0000870 | 0.0002512 | 0.0004273 | — |
| 64 | 2.7500 | 0.0000950 | 0.0002512 | 0.0004289 | — |
| 64 | 3.0000 | 0.0000717 | 0.0002512 | 0.0004309 | — |

At 16 cells and 3 s, the 8 × 8 and 16 × 16 normal-linear marker estimates are 0.0089730 and 0.0088576 m². Their difference of 0.0001155 m² is smaller than the 0.0013713 m² difference between the finer estimate and PLIC. Both use the same MAC face means. The difference therefore measures sensitivity to the within-cell velocity and transport choices. [Refined marker histories](artifacts/leg_hysing/refined_material_quadrature.json)

With the same 16-cell face velocities, the bicubic streamfunction gives 0.0076063 and 0.0075987 m² for 8 × 8 and 16 × 16 markers. The finer estimate is 0.0001124 m² above PLIC. Smoothing the within-cell velocity changes this estimate by 0.001259 m² relative to the normal-linear result.

At 32 cells the 4 × 4 normal-linear estimate retains 0.0021531 m², compared with 0.0013650 m² for PLIC. The reference TP2D skirt area is 0.0020864 m². Agreement in total area alone does not establish overlap with the reference satellites. [Geometric reference comparisons](HYSING-GEOMETRIC-OVERLAP.md)

At 64 cells the terminal PLIC skirt contains 0.00007165 m². The 1 × 1 and 2 × 2 marker estimates are 0.00025123 and 0.00043094 m². Even the larger estimate is only 20.7% of the TP2D skirt area. The spread between marker quadratures is about 42% of the larger estimate.

Material triangles provide a second measurement with exact integration of each affine image across the cut. [Triangle integrity, velocity interpolation and rigid-orbit controls](HYSING-MATERIAL-ELEMENTS.md)

## Material inside the reference skirts

At 3 s, sum the gas area weights of all markers below the cut whose positions fall inside each group's independent polygon union. Ray intersections use the published trace points and the same closing chords as the geometric overlap study. The three reference skirt areas are 0.0020864 m² for TP2D, 0.0053107 m² for FreeLIFE and 0.0027349 m² for MooNMD. The table reports material area in m² inside each outline. [Source polygons, captured mass and retained fractions](artifacts/leg_hysing/material_reference_locations.json)

| Parent diameter (cells) | Velocity | Subdivisions per axis | Material skirt | Inside TP2D | Inside FreeLIFE | Inside MooNMD |
|---:|---|---:|---:|---:|---:|---:|
| 16 | normal | 4 | 0.0082181 | 0.0000000 | 0.0002490 | 0.0005732 |
| 16 | normal | 8 | 0.0089730 | 0.0000000 | 0.0002368 | 0.0007154 |
| 16 | normal | 16 | 0.0088576 | 0.0000000 | 0.0002861 | 0.0007390 |
| 16 | smooth | 4 | 0.0079985 | 0.0000000 | 0.0007017 | 0.0008377 |
| 16 | smooth | 8 | 0.0076063 | 0.0000000 | 0.0004867 | 0.0010594 |
| 16 | smooth | 16 | 0.0075987 | 0.0000000 | 0.0004617 | 0.0009037 |
| 32 | normal | 4 | 0.0021531 | 0.0002693 | 0.0005007 | 0.0005069 |
| 32 | normal | 8 | 0.0021545 | 0.0001627 | 0.0005218 | 0.0004992 |
| 32 | normal | 16 | 0.0021347 | 0.0002292 | 0.0004979 | 0.0004733 |
| 32 | smooth | 4 | 0.0019648 | 0.0001987 | 0.0004632 | 0.0004570 |
| 32 | smooth | 8 | 0.0020264 | 0.0001783 | 0.0004536 | 0.0004925 |
| 32 | smooth | 16 | 0.0020470 | 0.0002030 | 0.0004683 | 0.0004872 |
| 64 | normal | 2 | 0.0004309 | 0.0002008 | 0.0000848 | 0.0000039 |
| 64 | normal | 4 | 0.0005183 | 0.0001410 | 0.0001001 | 0.0000417 |

At 16 cells, all six spatial quadrature and interpolation combinations place zero sampled material inside the two TP2D satellites. For the smooth interpolant at 16 × 16, 0.0004617 m² lands in the FreeLIFE skirt and 0.0009037 m² in the MooNMD skirt. A small unresolved intersection could still fall between material samples.

At 32 cells the normal interpolant puts material inside both the TP2D polygon union and the other two reference unions at each sampling density. With 16 × 16 markers per cell, the captured area is 0.0002292 m² for TP2D, about 11% of the published TP2D skirt area. The spread across the three marker densities is 0.0001627–0.0002693 m² for TP2D. This sensitivity limits the precision of its captured area.

The 32-cell smooth velocity gives 0.0002030 m² inside TP2D at the finest marker sampling, about 9.7% of the reference skirt. All six 32-cell combinations intersect all three reference polygon unions. The total smooth-marker skirt is 0.0020470 m² at that sampling, leaving most material outside the TP2D satellites despite the similar total area.

At 64 cells the normal velocity carries 0.0002008 and 0.0001410 m² of material into the digitized TP2D skirts for 2 and 4 subdivisions per axis. This is 9.6% and 6.8% of their area. The Eulerian PLIC field at the same time has no overlap with either TP2D satellite. The material tracking uses the computed velocity field from 2 to 3 s. Marker quadrature changes the captured mass. [Original segment comparison](HYSING-FEATFLOW.md)

## Original FeatFlow material locations

The same terminal markers were scored against both the [original segment files](HYSING-FEATFLOW.md) and the digitized Lethe contours. Each entry is the area of advected material in m² below the cut and inside the stated contour. At 16 cells per diameter, TP2D captures only roundoff at all three quadrature densities. At the finest sampling on that mesh, the original MooNMD contour captures 0.0004255 m² and the digitized contour captures 0.0007390 m². The [paired measurements](artifacts/leg_hysing/featflow_marker_locations.json) include both sources for every group.

| Cells per diameter | Subdivisions per axis | Original TP2D | Original FreeLIFE | Original MooNMD | Digitized MooNMD |
|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 0.0000000 | 0.0002580 | 0.0002859 | 0.0005732 |
| 16 | 8 | 0.0000000 | 0.0002604 | 0.0004642 | 0.0007154 |
| 16 | 16 | 0.0000000 | 0.0002868 | 0.0004255 | 0.0007390 |
| 32 | 4 | 0.0003258 | 0.0004173 | 0.0005545 | 0.0005069 |
| 32 | 8 | 0.0001761 | 0.0004057 | 0.0005338 | 0.0004992 |
| 32 | 16 | 0.0002398 | 0.0003989 | 0.0005123 | 0.0004733 |
| 64 | 2 | 0.0002008 | 0.0000541 | 0.0000036 | 0.0000039 |
| 64 | 4 | 0.0001410 | 0.0000975 | 0.0000398 | 0.0000417 |

## Reproduce

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_material_transport.py --inventory-control --cpd 16 32 64 --subdivisions 1 2 4 8
python scripts/verify_hysing_material_transport.py --cpd 16 32 --subdivisions 2 4 --substeps 1 2
python scripts/verify_hysing_material_transport.py --cpd 64 --subdivisions 1 2 --substeps 1
python scripts/verify_hysing_material_transport.py --cpd 16 --subdivisions 8 16 --substeps 1
python scripts/verify_hysing_material_transport.py --smooth-velocity --cpd 16 --subdivisions 4 8 16 --substeps 1
python scripts/verify_hysing_material_transport.py --reference-checkout "$LETHE_CHECKOUT" --cpd 16 32 --subdivisions 4 8 16 --substeps 1
python scripts/verify_hysing_material_transport.py --reference-checkout "$LETHE_CHECKOUT" --smooth-velocity --cpd 16 32 --subdivisions 4 8 16 --substeps 1
python scripts/verify_hysing_material_transport.py --reference-checkout "$LETHE_CHECKOUT" --cpd 64 --subdivisions 2 4 --substeps 1
python scripts/verify_hysing_material_transport.py --reference-checkout "$LETHE_CHECKOUT" --featflow-directory "$FEATFLOW" --cpd 16 32 --subdivisions 4 8 16 --substeps 1
python scripts/verify_hysing_material_transport.py --reference-checkout "$LETHE_CHECKOUT" --featflow-directory "$FEATFLOW" --cpd 64 --subdivisions 2 4 --substeps 1
python -m pytest -q tests/test_vof_plic_interface.py
```
