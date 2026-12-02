# Affine face velocities for geometric transport

TensorFVM can integrate a tangentially varying normal velocity across each MAC face. The solver reconstructs two endpoint speeds with a limited slope that preserves the MAC mean. During a directional sweep the profile is frozen. Where the normal speed changes sign, each donor contributes the PLIC liquid area in its swept trapezoid or triangle. Shared signed phase transfers and separate positive-direction mass transfers are available to momentum transport. The peak endpoint speed enters the time-step bound.

## Single-face reference

An independent one-dimensional quadrature integrates the wet width between the physical face and its displaced edge. The case matrix has ten PLIC plane orientations, three offsets and four velocity profiles, including opposed flow on one face. It measures signed liquid transfer in units of cell area using the standard advection entry point and ELVIRA reconstruction.

| Face velocity | Maximum absolute transfer error | RMS transfer error |
|---|---:|---:|
| centre | 0.1061529 | 0.05952648 |
| half | 0.04721937 | 0.01374036 |
| affine | 2.220446e-16 | 6.451718e-17 |

## Deforming the original FeatFlow polygons

Prescribe vertical shear v = 1.5(x−0.5) for one second, then reverse it for one second. The exact deformed polygons follow by moving each vertex. The table reports the returned field's L1 error below the skirt cut as a percentage of exact gas area there. All three face treatments use the same step count and initial field at each resolution. [Original files](HYSING-FEATFLOW.md) · [All errors, including the stretched state](artifacts/leg_hysing/affine_face_transport.json)

| Cells per diameter | Face velocity | Reconstruction | TP2D (%) | FreeLIFE (%) | MooNMD (%) |
|---:|---|---|---:|---:|---:|
| 16 | centre | youngs | 5.512 | 87.579 | 97.331 |
| 16 | centre | elvira | 19.864 | 78.458 | 98.942 |
| 16 | half | youngs | 5.681 | 86.702 | 96.606 |
| 16 | half | elvira | 17.377 | 77.914 | 98.767 |
| 16 | affine | youngs | 5.655 | 86.339 | 96.597 |
| 16 | affine | elvira | 17.418 | 77.421 | 98.690 |
| 32 | centre | youngs | 35.370 | 49.485 | 85.207 |
| 32 | centre | elvira | 37.404 | 47.296 | 82.868 |
| 32 | half | youngs | 35.038 | 49.450 | 85.394 |
| 32 | half | elvira | 35.685 | 45.797 | 83.009 |
| 32 | affine | youngs | 34.868 | 49.423 | 85.424 |
| 32 | affine | elvira | 35.873 | 45.839 | 83.137 |
| 64 | centre | youngs | 5.974 | 21.999 | 59.521 |
| 64 | centre | elvira | 4.298 | 22.663 | 55.626 |
| 64 | half | youngs | 5.865 | 21.882 | 60.665 |
| 64 | half | elvira | 4.120 | 22.598 | 55.275 |
| 64 | affine | youngs | 5.818 | 21.876 | 59.721 |
| 64 | affine | elvira | 4.107 | 22.482 | 55.217 |

## Coupled Hysing Case 2

Change the curvature to component_facet at 1.5 s with corrected PLIC momentum and implicit stress. The affine arm also activates the affine face profile at 1.5 s. The three Jaccard values compare gas below the skirt cut at 3 s. Velocity transport uses net face mass in both arms. [Signed satellite locations and areas](HYSING-SATELLITE-OFFSETS.md)

| Cells per diameter | Face velocity | Terminal contours | Worst circularity error | TP2D skirt Jaccard | FreeLIFE skirt Jaccard | MooNMD skirt Jaccard |
|---:|---|---:|---:|---:|---:|---:|
| 16 | centre | 3 | 0.22063 | 0.03481 | 0.23756 | 0.14003 |
| 16 | affine | 3 | 0.24016 | 0.05259 | 0.27677 | 0.06948 |
| 32 | centre | 3 | 0.32432 | 0.00000 | 0.02418 | 0.01294 |
| 32 | affine | 1 | 0.38214 | 0.00000 | 0.00201 | 0.00180 |
| 64 | centre | 3 | 0.31569 | 0.00000 | 0.00000 | 0.00490 |
| 64 | affine | 3 | 0.32851 | 0.00000 | 0.00000 | 0.00000 |

At 32 cells the affine arm has one terminal contour. The face-centre arm has three. The planar integration control and the coupled satellite measurements therefore support different conclusions about accuracy.

## Reproduction

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_plic_affine_face.py
python scripts/verify_hysing_fragment_shear.py "$FEATFLOW" --featflow --cpd 16 32 64 --linear-face-flux
python scripts/verify_hysing_featflow.py "$FEATFLOW" --breakup-history --terminal-shape --cpd 16 32 64 --implicit-viscosity --flux-corrected-momentum --breakup-curvature component_facet --linear-face-flux
```
