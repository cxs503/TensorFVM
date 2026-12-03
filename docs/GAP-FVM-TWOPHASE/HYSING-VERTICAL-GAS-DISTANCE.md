# Vertical redistribution of the Hysing gas inventory

Use the [matched Case 2 carrier experiment](HYSING-MIDPOINT-MATERIAL-CARRIER.md) at 3 s. Sum gas area by horizontal row and divide each profile by its own total area. Within a row the resulting vertical density is constant. Its cumulative distribution is piecewise linear. The integral of the absolute difference between numerical and reference cumulative distributions is their one-dimensional Wasserstein distance. This is the mean vertical distance required to rearrange unit gas mass into the reference distribution, allowing gas to be placed freely in the horizontal direction.

Positive cumulative excess means gas has to move upward. Integrating positive and negative portions separately gives U and D in metres. The distance is U+D and the reference row-centroid height minus the computed row-centroid height is U−D. Split an interval where the cumulative difference changes sign before integrating its two triangles. These are row-averaged observations, so their centroid can differ from observations that use subcell moments.

The independent controls translate a slab by 0.5 m and rearrange two equal outer masses into a central row. In the latter case the centroid stays fixed while the exact distance is 0.75 m. For every Hysing profile an independent SciPy calculation distributes each row mass over 256 evenly spaced point masses. Replacing each continuous row by its point representation moves gas by at most half a subrow, bounding the difference between the two distances by one subrow width.

| Cells per diameter | Step factor | Flux carrier | TP2D distance (mm) | FreeLIFE distance (mm) | MooNMD distance (mm) | Signed TP2D centroid difference (mm) |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 1.0 | step-start | 59.9761 | 47.6080 | 60.5972 | 59.9761 |
| 8 | 1.0 | projected midpoint | 55.8803 | 43.5123 | 56.5015 | 55.8803 |
| 8 | 0.5 | step-start | 58.2823 | 45.9143 | 58.9035 | 58.2823 |
| 8 | 0.5 | projected midpoint | 56.2729 | 43.9048 | 56.8940 | 56.2729 |
| 16 | 1.0 | step-start | 7.0830 | 8.5819 | 7.7930 | 5.0083 |
| 16 | 1.0 | projected midpoint | 8.1012 | 9.3223 | 8.8291 | 4.4500 |

At 8 cells per diameter, the full-step midpoint predictor reduces the TP2D distance by 4.096 mm. At 16 cells per diameter it moves the centroid 0.558 mm closer to TP2D while increasing the vertical distance from 7.083 to 8.101 mm. The signed centroid difference can mask opposing changes at different heights. The maximum difference to independent discrete transport quadrature across the 18 comparisons is 3.118e-09 m.

The archive includes all numerical and reference row areas in m², six source digests, both directed distances, the maximum cumulative difference and its elevation. [Quantitative results and downloadable profiles](artifacts/leg_hysing/midpoint_vertical_distance.json)

Repeat the three Case 2 feedback commands in the linked experiment with this revision. They also emit the vertical profiles. Then run:

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_hysing_vertical_transport.py
python scripts/verify_hysing_vertical_distance.py midpoint-8-1.json midpoint-8-0.5.json midpoint-16-1.json
```
