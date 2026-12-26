# Two-plane geometry for under-resolved gas strips

A band in a unit square is the region between two parallel planes. Given its normal, occupied fraction and first moment projected onto the unit normal about the cell centre, TensorFVM can now recover both plane offsets. Let β be the area below the lower plane. The upper plane then bounds area β + f for band fraction f. The difference of the two half-plane moments increases with β, so a bracketed inversion gives both offsets while enforcing the fraction. Shared face apertures intersect both cells' band traces.

The geometry control independently clips the unit square with both planes and evaluates area and first moments by polygon integration. Across 198 oblique and axis-aligned mixed cuts the maximum area discrepancy is 2.23e-16 cell areas, the maximum projected first-moment discrepancy is 7.03e-17 in unit-cell coordinates, and the maximum symmetric difference is 2.39e-15 cell areas.

## Connectivity of a known strip

A straight strip crosses a 12 × 12 observation patch. For each width, four orientations and two subcell offsets give eight cases. Polygon intersections supply exact cell fractions and moments. The band reconstruction receives the imposed normal and projected first moment. Youngs receives only the same cell fractions. Aperture errors are divided by face length. These inputs isolate the geometry that an interface transport method would need to preserve. [All geometries and apertures](artifacts/leg_hysing/parallel_band_geometry.json) · [Resolution on connected lobes](HYSING-THIN-NECK-RESOLUTION.md)

| Width (cells) | Native connected / 8 | Youngs connected / 8 | Band connected / 8 | Max Youngs aperture error | Max band aperture error |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 8 | 3 | 8 | 0.4087 | 5.218e-15 |
| 0.5 | 8 | 5 | 8 | 0.6866 | 7.715e-09 |
| 1 | 8 | 7 | 8 | 0.5415 | 6.439e-15 |
| 2 | 8 | 8 | 8 | 0.6292 | 4.552e-15 |

The result establishes the inversion and face geometry with supplied moments and normal. A time-dependent Hysing solver also needs a conservative update for the subcell moments and an estimate of the band direction. The current Hysing runs retain the established transport scheme.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python scripts/verify_plic_parallel_band.py
```
