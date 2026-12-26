# Circular arcs from three volume-averaged height columns

Select `height_circular` in the balanced CSF solver or the Hysing trajectory CLI. On a supported monotone graph, fit three adjacent column means with a local circle. In coordinates scaled by the column width, its graph satisfies y = px + K(x²+y²)/2. Two differences of column means eliminate the vertical offset. Four-point Gauss integration per column and a Newton solve recover p and K. The signed height curvature is −K/(Δx√(1+p²)). Reject a fit that approaches a vertical tangent across the stencil or fails the residual check and use the three-column difference. At cells without a height graph use the existing parabolic facet reconstruction.

For exact liquid fractions outside a circular gas bubble of radius 0.25 m, the liquid-minus-gas pressure is −1.96/0.25 = −7.84 Pa. Compare each mixed-cell-weighted CSF face force with that jump times the discrete liquid-fraction gradient. Divide the Euclidean norm of the force error by the norm of that gradient to obtain a pressure error in Pa. This tests force balance for the initial interface.

| Cells/diameter | Offset in cells | Three-column error (Pa) | Circular fit error (Pa) |
|---:|---|---:|---:|
| 8 | [0.0, 0.0] | 0.36712139 | 0.31167715 |
| 8 | [0.25, 0.375] | 0.30833534 | 0.1739699 |
| 16 | [0.0, 0.0] | 0.065289661 | 0.0099414888 |
| 16 | [0.25, 0.375] | 0.072692741 | 0.023140264 |
| 32 | [0.0, 0.0] | 0.015970876 | 3.53759e-09 |
| 32 | [0.25, 0.375] | 0.016161358 | 1.0815297e-07 |

On a 1 m wavelength, 0.07 m amplitude cosine with phase 0.31 rad, compare cell curvature with −z″/(1+z′²)^(3/2). Weight by α(1−α) and exclude the four outer columns at each wall.

| Cells/wavelength | Three-column RMS (1/m) | Circular fit RMS (1/m) |
|---:|---:|---:|
| 32 | 0.005781767 | 0.008836708 |
| 64 | 0.001733536 | 0.002678408 |
| 128 | 0.0004039265 | 0.0006202238 |

[Analytical comparisons](artifacts/leg_hysing/circular_height_disk_pressure.json) · [Case 2 startup through 0.03 s](artifacts/leg_hysing/circular_height_cli_startup.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_height_function_curvature.py tests/test_two_phase_curvature.py
python scripts/verify_hysing_circular_height.py --check-against "$d/circular_height_disk_pressure.json"
python -m tensorfvm.twophase_gap.hysing_trajectory "$d/hysing_trajectory_reference.json" --case 2 --cpd 8 16 --end .03 --curvature height_circular --mixed-cell-weighting >/tmp/circular-startup.json
cmp /tmp/circular-startup.json "$d/circular_height_cli_startup.json"
```
