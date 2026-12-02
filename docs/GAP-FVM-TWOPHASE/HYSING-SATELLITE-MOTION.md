# Motion of detached Hysing gas contours

The calculation compares the displacement of each numerical satellite centroid with the integral of the computed fluid velocity over the same sample intervals. It uses Hysing Case 2, implicit stress, corrected PLIC momentum and the component curvature switch at 1.5 s. The two face profiles are the face-centre value and the affine reconstruction. Sampling begins at 2 s and ends at 3 s, at the first accepted step at or after each nominal observation. The integrator keeps its usual adaptive steps and fixed checkpoints.

Extract the clockwise gas loops of the cell-centred half-fraction contour. Exclude the parent. Integrate the MAC velocity over each detached polygon by splitting it at grid faces, polygon vertices and edge crossings. Within a cell, the normal component varies linearly between its two faces. Two-point Gauss integration in each horizontal band integrates the resulting quadratic exactly. The control with affine velocity on an oblique triangle spans rectangular cells and has an analytic area mean.

The table sums only intervals with exactly one detached loop on that side at both ends. Gaps or multiple fragments reduce the covered duration. The displacement residual subtracts the time-trapezoidal integral of the polygon-mean MAC velocity from the observed centroid displacement. The residual can include changes in contour area and shape, quadrature in time, or a change of loop identity between samples. The original TP2D data supply the terminal satellite positions. [Samples, interval displacements and original offsets](artifacts/leg_hysing/featflow_satellite_motion.json) · [Terminal location comparison](HYSING-SATELLITE-OFFSETS.md)

| Cells per diameter | Face velocity | Side | Intervals | Covered time (s) | Centroid Δx (mm) | Centroid Δy (mm) | x residual (mm) | y residual (mm) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 16 | centre | left | 17 | 0.397 | +0.89 | +12.45 | +1.08 | +16.61 |
| 16 | centre | right | 17 | 0.397 | -0.89 | +12.45 | -1.08 | +16.61 |
| 16 | affine | left | 29 | 0.707 | +0.44 | -9.41 | -18.01 | +17.06 |
| 16 | affine | right | 29 | 0.707 | -0.44 | -9.41 | +18.01 | +17.06 |
| 32 | centre | left | 11 | 0.267 | +18.93 | -3.46 | -2.37 | +12.61 |
| 32 | centre | right | 18 | 0.443 | -30.93 | -10.95 | +6.17 | +17.23 |
| 32 | affine | left | 8 | 0.194 | +2.27 | -18.77 | -13.23 | +6.89 |
| 32 | affine | right | 8 | 0.194 | -2.27 | -18.77 | +13.23 | +6.89 |
| 64 | centre | left | 9 | 0.223 | +11.68 | -15.48 | -3.23 | +1.41 |
| 64 | centre | right | 10 | 0.248 | -12.09 | -19.05 | +2.66 | +1.08 |
| 64 | affine | left | 16 | 0.397 | +26.96 | -42.43 | +1.39 | -3.09 |
| 64 | affine | right | 10 | 0.248 | -16.46 | -30.25 | -1.32 | -3.11 |

## Time quadrature

Repeat the face-centre run at 80 nominal observations per second. Each common snapshot has identical polygon statistics. Compare the coarse velocity integral at 40 Hz with the sum of the refined integrals over the same time interval. An interval is included only if its finer subintervals all have a unique loop on that side. The last column is the largest change in the two-dimensional integrated displacement on one such interval. [Per-interval changes](artifacts/leg_hysing/satellite_time_quadrature.json)

| Cells per diameter | Side | Common intervals | Covered time (s) | Maximum change (mm) |
|---:|---|---:|---:|---:|
| 16 | left | 17 | 0.397 | 0.059 |
| 16 | right | 17 | 0.397 | 0.059 |
| 32 | left | 11 | 0.267 | 0.052 |
| 32 | right | 17 | 0.416 | 0.088 |
| 64 | left | 8 | 0.198 | 0.124 |
| 64 | right | 8 | 0.198 | 0.124 |

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_satellite_motion.py "$FEATFLOW" --cpd 16 32 64 --frequency 40
python scripts/verify_hysing_satellite_motion.py "$FEATFLOW" --cpd 16 32 64 --frequency 40 --linear-face-flux
python scripts/verify_hysing_satellite_motion.py "$FEATFLOW" --cpd 16 32 64 --frequency 80
```
