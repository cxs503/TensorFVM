# Phase-weighted donor positions for opposed momentum fluxes

With affine face velocity, a donor can send a wedge of gas and liquid across a face. For each signed stream, integrate the first moment of inward depth separately for both phases. Multiply each moment by the phase density, sum contributions from the primal faces of the MAC dual face, and divide by the transported mass. Reconstruct the donor velocity at that distance from the face with the existing bounded slope and shared flux limiter. The option applies to the opposed part of the mass flux. [Momentum scheme](HYSING-COUNTERFLOW-FCT.md)

For 120 planar cuts and face profiles, the largest absolute error in normalized affine liquid transfer is 2.23e-16 or less. Across 480 signed gas and liquid first moments, the maximum discrepancy against independent one-dimensional integration is 1.05e-16 or less. The rectangular velocity pulse has at most 2.78e-17 m/s error at density ratios 1, 10 and 1000. Both Hysing cases reproduce the SI trajectory in bubble units at 8 and 16 cells per diameter through 0.1 s. [Measured errors](artifacts/leg_hysing/swept_mass_centroids.json)

## Smooth-wave single-step RMS velocity error in m/s

| Cells | Equal affine streams, peak Courant | Equal affine streams, swept mass | Adjacent streams at density ratio 1000, peak Courant | Adjacent streams at density ratio 1000, swept mass |
|---:|---:|---:|---:|---:|
| 16 | 0.00067538 | 0.00064367 | 0.00316396 | 0.00316396 |
| 32 | 0.00011633 | 0.00010651 | 0.00054202 | 0.00054202 |
| 64 | 0.00002225 | 0.00001829 | 0.00009338 | 0.00009338 |
| 128 | 0.00000462 | 0.00000319 | 0.00001625 | 0.00001625 |

## Hysing Case 2 at 3 s

Both arms switch to component curvature and affine transport at 1.5 s. The reconstructed arm uses peak Courant donor positions. The centroids arm uses swept mass positions. At 32 cells both yield a single contour and zero TP2D skirt overlap. At 64 cells the swept-centroid run produces three contours. Its principal satellite areas are 13.67% and 14.66% of the TP2D originals, compared with 15.77% and 16.01% for the peak Courant reconstruction. The improved smooth-wave error does not carry over to the terminal satellite areas. [Threshold-dependent satellite area](HYSING-CONNECTED-PHASE-INVENTORY.md) · [Measured motion](HYSING-SATELLITE-EPISODES.md)

| Cells per diameter | Arm | Contours | TP2D skirt Jaccard | FreeLIFE skirt Jaccard | MooNMD skirt Jaccard |
|---:|---|---:|---:|---:|---:|
| 16 | reconstructed | 3 | 0.09961 | 0.35402 | 0.05703 |
| 16 | centroids | 3 | 0.07818 | 0.31417 | 0.06995 |
| 32 | reconstructed | 1 | 0.00000 | 0.01201 | 0.00000 |
| 32 | centroids | 1 | 0.00000 | 0.01231 | 0.00000 |
| 64 | reconstructed | 3 | 0.00000 | 0.00000 | 0.00095 |
| 64 | centroids | 3 | 0.00000 | 0.00000 | 0.00000 |

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
opts="--linear-face-flux --reconstruct-counterflow --swept-mass-centroids"
python scripts/verify_plic_affine_face.py --depth-moments
python scripts/verify_plic_counterflow_momentum.py --flux-corrected $opts
python scripts/verify_plic_counterflow_momentum.py --flux-corrected $opts --smooth --cells 16 32 64 128
python scripts/verify_hysing_units.py --vof-scheme plic --conservative-stress --harmonic-vertex --pressure-preconditioner amg --implicit-viscosity --directional-momentum --flux-corrected-momentum $opts
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --terminal-shape --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature component_facet --directional-momentum $opts
```
