# One-face extension of circular height curvature

Select `height_circular_extended` in balanced CSF. Use the [three-column circular reconstruction](HYSING-CIRCULAR-HEIGHT-CURVATURE.md) in cells with a height graph. For a mixed cell without a graph, average estimates from face-adjacent mixed neighbours with original graph support. Require the dot product of smoothed unit normals to exceed cos(45°) and weight each accepted neighbour by α(1−α). A newly filled value cannot become a donor. When no neighbour qualifies use the local parabolic facet fit.

Test the 0.25 m radius circular gas bubble with σ = 1.96 N/m and zero gravity. Compare the initial mixed-cell-weighted forces with the gradient of the exact 7.84 Pa gas pressure excess. Independently integrate 40 steps of 0.125 ms. The two rightmost columns report the maximum absolute face velocity component reached over these steps. The reference is zero. Check both circle offsets, a varying-curvature cosine, and the zero-tension control.

| Cells/diameter | Offset in cells | Original force error (Pa equivalent) | Extended error (Pa) | Original window peak (mm/s) | Extended peak (mm/s) |
|---:|---|---:|---:|---:|---:|
| 8 | [0.0, 0.0] | 0.311677 | 0.113911 | 0.037201 | 0.0180742 |
| 8 | [0.25, 0.375] | 0.17397 | 5.00736e-05 | 0.0265163 | 8.75748e-06 |
| 16 | [0.0, 0.0] | 0.00994149 | 3.38006e-07 | 0.00151749 | 1.14495e-07 |
| 16 | [0.25, 0.375] | 0.0231403 | 3.68684e-06 | 0.0108736 | 2.00168e-06 |
| 32 | [0.0, 0.0] | 3.53759e-09 | 3.53759e-09 | 2.77091e-09 | 2.77091e-09 |
| 32 | [0.25, 0.375] | 1.08153e-07 | 1.01983e-08 | 9.28327e-08 | 1.71825e-08 |

[Force and wave records](artifacts/leg_hysing/extended_circular_height_forces.json) · [Coupled pressure and velocity](artifacts/leg_hysing/extended_circular_height_equilibrium.json)

```sh
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m pytest -q tests/test_two_phase_curvature.py tests/test_height_function_curvature.py
python scripts/verify_hysing_circular_height.py --extend --check-against "$d/extended_circular_height_forces.json"
python scripts/verify_hysing_circular_equilibrium.py --extend --check-against "$d/extended_circular_height_equilibrium.json"
```
