# Initial Hysing acceleration with finite-width pressure strips

Release the standard 0.5 m diameter circular bubble from rest in the sealed 1 × 2 m tank under 0.98 m/s² gravity. At release this experiment isolates the gravity impulse. For both material sets, integrate the exact circular disk over rectangles centred on the horizontal and vertical MAC pressure links. Their axial length is one cell and their transverse widths are 0, 0.5 or 1 cell; at zero width use the exact chord. Repeat the pressure projection with the production piecewise-linear interface (PLIC) fractions. For each density field use the same conservative pressure matrix with flux-residual correction. Measure the resulting acceleration against the independent two-fluid impulsive potential inside the disk, sampling the core up to 0.75 radii and the outer annulus separately.

| Case at 64 cells/diameter | Width (cells) | Max absolute PLIC fraction error | Rim vector RMS with exact disk (m/s²) | Rim vector RMS with PLIC (m/s²) |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0.02919 | 0.119812 | 0.120283 |
| 1 | 0.5 | 0.00927 | 0.135534 | 0.135769 |
| 1 | 1 | 0.00463 | 0.167701 | 0.168061 |
| 2 | 0 | 0.02919 | 0.179221 | 0.179258 |
| 2 | 0.5 | 0.00927 | 0.242258 | 0.243221 |
| 2 | 1 | 0.00463 | 0.315845 | 0.317618 |

Averaging over a wider strip reduces the face fraction discrepancy against the exact disk. It also changes the projected initial acceleration: even with exact disk geometry the Case 2 rim error grows from 0.179221 to 0.315845 m/s². The impact of strip width is therefore already present in the projection with perfect geometric data. Whether the full three-second speed improves requires the evolving-interface comparison.

The archive contains both cases on 8, 16, 32 and 64 cells per diameter. The zero-width results reproduce the original chord study. Summing all face rectangles in each transverse band independently recovers the integral of the circular chord; both full-width grids recover πR². The external physical parameters and impulsive transmission problem are documented in [the initial buoyancy study](HYSING-INITIAL-BUOYANCY.md).

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_disk_pressure_strips.py --check-against "$d/initial_disk_pressure_strips.json"
python -m pytest -q tests/test_hysing_cut_link_projection.py tests/test_plic_link_pressure.py
```

[24 grid, strip and material combinations](artifacts/leg_hysing/initial_disk_pressure_strips.json) · [Three-second pressure-strip trajectory comparisons](HYSING-PRESSURE-AMG.md)
