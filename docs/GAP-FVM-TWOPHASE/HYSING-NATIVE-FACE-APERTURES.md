# Face contacts in the original FeatFlow polygons

For each interior grid face, intersect the original segments with the supporting grid line. Form the gas intervals on either side of the line using the even–odd rule within each contour and the union over contours. Intersect the two one-sided traces, clip the result to each face and divide by face length. This handles a polygon edge lying exactly along a grid line. Use the same cell-integrated gas areas and one graph node per occupied cell for the native and PLIC comparisons. Two disjoint subcell fragments that occupy one cell can share a graph node.

A face is open when the common gas interval exceeds 1e-8 of the face length. A false closure has positive native passage above that floor and zero or subthreshold reconstructed passage. The converse is a false opening. [Three PLIC reconstructions, both length errors and source digests](artifacts/leg_hysing/native_contact_apertures.json)

| Cells per diameter | Group | Native contours | Native grid components | Native detached (cm²) | Youngs false closures | Youngs false openings | Youngs detached (cm²) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | TP2D | 6 | 5 | 22.104 | 6 | 0 | 23.782 |
| 16 | FreeLIFE | 4 | 3 | 46.570 | 18 | 0 | 77.429 |
| 16 | MooNMD | 1 | 1 | 0.000 | 20 | 0 | 34.598 |
| 32 | TP2D | 6 | 5 | 22.104 | 5 | 0 | 22.202 |
| 32 | FreeLIFE | 4 | 3 | 46.570 | 32 | 2 | 65.831 |
| 32 | MooNMD | 1 | 1 | 0.000 | 36 | 0 | 31.789 |
| 64 | TP2D | 6 | 6 | 22.200 | 6 | 0 | 22.484 |
| 64 | FreeLIFE | 4 | 3 | 46.570 | 32 | 1 | 47.688 |
| 64 | MooNMD | 1 | 1 | 0.000 | 32 | 0 | 30.795 |
| 128 | TP2D | 6 | 6 | 22.200 | 9 | 0 | 22.259 |
| 128 | FreeLIFE | 4 | 3 | 46.570 | 33 | 1 | 46.644 |
| 128 | MooNMD | 1 | 1 | 0.000 | 12 | 0 | 0.000 |

The original MooNMD shape stays connected on all four grids. At 64 cells, reconstructing its cell fractions with Youngs closes 32 native passages and yields about 30.8 cm² of apparent detached gas. At 128 cells it still closes 12 faces, while the apparent detached area falls below 0.01 cm². The impact of closing a face depends on the alternative paths through the gas region. [Thin-neck analytic control](HYSING-THIN-NECK-RESOLUTION.md)

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/verify_hysing_reference_apertures.py "$FEATFLOW" --cpd 16 32 64 128
```
