# Conservative transport of general phase moments

For each occupied fraction the extremal phase moment in a specified linear direction is attained by filling the corresponding side of a plane. Orient a single cut so its centred moment vector is collinear with the measured vector. Its reflected cut has identical area and opposite first moment. A convex combination of the two gas indicators reproduces the cell area and vector first moment while keeping phase density in [0,1]. An independently identified parallel band can replace the mixture when both of its moments match to roundoff. [Band discovery and single-cut direction](HYSING-BAND-MOMENT-TRANSPORT.md)

## Uniform advection of original polygons

Shift each original terminal shape by (0.0625, −0.03125) m, then reverse. Each step is (+0.25, −0.125) cells on the outbound path. Only the initial phase moments come from the original polygons. Each subsequent step reconstructs from the transported field. The table reports the cellwise absolute difference divided by reference gas area after returning, in percent. For the moment remap, adding back the signed gas volumes that crossed either periodic boundary checks the unwrapped centroid. All archived return centroids close within 1e-12 m on both axes. [Displaced and returned states, area errors and periodic crossings](artifacts/leg_hysing/phase_moment_remap.json)

| Cells per diameter | Group | Youngs (%) | Moment mixture (%) | Moment mixture with exact band detection (%) |
|---:|---|---:|---:|---:|
| 16 | TP2D | 1.1688 | 0.7817 | 0.7817 |
| 16 | FreeLIFE | 4.1513 | 3.5806 | 3.5806 |
| 16 | MooNMD | 2.6888 | 2.1487 | 2.1487 |
| 32 | TP2D | 0.7435 | 0.2797 | 0.2797 |
| 32 | FreeLIFE | 3.2185 | 2.5130 | 2.5130 |
| 32 | MooNMD | 2.4171 | 1.6326 | 1.6326 |
| 64 | TP2D | 0.3043 | 0.0916 | 0.0916 |
| 64 | FreeLIFE | 1.4693 | 0.7102 | 0.7102 |
| 64 | MooNMD | 1.3429 | 1.1285 | 1.1285 |

## Spatially varying shear

Prescribe the displacement along x on all horizontal grid lines and interpolate linearly across each row, or exchange the two axes. Within a donor band, intersect the two planes with each receiver footprint. In a slice across the cell, both interval endpoints vary affinely between crossings. Two-point Gauss quadrature integrates the strip area and both receiving-frame first moments exactly on each such interval. The displacement may change sign within a face. On 48 analytically deformed strip cases, including opposed edge velocities, the maximum cell area and first-moment errors are 2.84e-15 and 1.25e-15.

For the original polygons, prescribe v = 1.5(x−0.5) for one second, then reverse for one second. The original affine-face Youngs and moment arms use the same grid and time steps. The global and skirt errors are relative L1 differences of the gas fractions in the whole box and below y = 0.8125 m respectively, expressed as percentages. [Original reference and affine-face runs](HYSING-AFFINE-FACE-TRANSPORT.md)

| Cells per diameter | Group | Steps per leg | Global Youngs (%) | Global moments (%) | Skirt Youngs (%) | Skirt moments (%) |
|---:|---|---:|---:|---:|---:|---:|
| 16 | TP2D | 59 | 1.431 | 0.448 | 5.655 | 25.254 |
| 16 | FreeLIFE | 59 | 5.167 | 1.026 | 86.339 | 22.364 |
| 16 | MooNMD | 59 | 3.118 | 0.939 | 96.597 | 28.116 |
| 32 | TP2D | 119 | 0.603 | 0.152 | 34.868 | 6.947 |
| 32 | FreeLIFE | 119 | 2.376 | 0.809 | 49.423 | 14.959 |
| 32 | MooNMD | 119 | 2.032 | 0.440 | 85.424 | 31.499 |
| 64 | TP2D | 239 | 0.139 | 0.071 | 5.818 | 3.469 |
| 64 | FreeLIFE | 239 | 1.159 | 0.410 | 21.876 | 10.730 |
| 64 | MooNMD | 239 | 1.091 | 0.246 | 59.721 | 13.245 |

At 32 cells all three skirt errors decrease. At 16 cells the TP2D skirt return error increases from 5.66% to 25.25%, while FreeLIFE and MooNMD improve. Both tests prescribe velocity and initialise moments from the reference shape. A coupled rising-bubble calculation must generate its own velocity and update moments consistently with that velocity.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_moment_shear.py
python scripts/verify_hysing_moment_remap.py "$FEATFLOW" --cpd 16 32 64
python scripts/verify_hysing_fragment_shear.py "$FEATFLOW" --featflow --linear-face-flux --cpd 16 32 64
python scripts/verify_hysing_fragment_shear.py "$FEATFLOW" --featflow --moment-transport --cpd 16 32 64
```
