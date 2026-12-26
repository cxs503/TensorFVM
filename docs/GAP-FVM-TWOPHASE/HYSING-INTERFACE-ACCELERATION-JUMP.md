# One-sided acceleration traces at a circular gas–liquid interface

Start with the exact Hysing disk at rest in its sealed 1 × 2 m tank, apply gravity for 10 μs and turn off surface tension. All runs use the native pressure projection. At this initial instant the normal acceleration is continuous. The continuous tangential pressure gradient implies (aₗ − g)·t = (ρg/ρₗ)(ag − g)·t. Obtain the gas acceleration from the independent finite-box harmonic potential. Test both transmission conditions against the exterior multipoles at 32 off-collocation angles. Compare both material cases and all four pressure-face rules at 8, 16, 32 and 64 cells per diameter.

Estimate each trace by bilinearly interpolating the native MAC velocity on its own side, at distances 2h and 3h from the circle, dividing by the time step, and extrapolating as 3a(2h)−2a(3h). Sample 128 and 256 angles. The reported errors include interpolation and extrapolation; they are measured on this first impulse. The one-cell parallel rule with the optional energy limit uses G = 1.25.

| Case 2 cells/diameter | Rule | Tangential jump error | Normal jump error | Gas trace vector error |
|---:|---|---:|---:|---:|
| 16 | arithmetic | 0.20560 | 0.28926 | 0.33544 |
| 16 | series | 0.15676 | 0.24930 | 0.27150 |
| 16 | parallel | 0.19723 | 0.26525 | 0.30932 |
| 16 | limited_parallel | 0.18205 | 0.26695 | 0.30156 |
| 64 | arithmetic | 0.17886 | 0.17846 | 0.25243 |
| 64 | series | 0.14330 | 0.14396 | 0.20280 |
| 64 | parallel | 0.17649 | 0.22901 | 0.28429 |
| 64 | limited_parallel | 0.19146 | 0.18154 | 0.26322 |

All table values are angular RMS errors in m/s². Doubling the angular samples changed the RMS tangential jump error by at most 0.023878 m/s² across all 32 cases. The largest independent exterior transmission residual was 9.5768e-07 m/s². The exact normal jump is zero.

[Finite-box reference](HYSING-INITIAL-BUOYANCY.md) · [Full measurements](artifacts/leg_hysing/acceleration_jump_256.json) · [Planar pressure impulse](STRATIFIED-PRESSURE-VELOCITY.md)

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_acceleration_jump.py --reference-only --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/acceleration_jump_reference.json
python scripts/verify_hysing_acceleration_jump.py --angles 128 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/acceleration_jump_128.json
python scripts/verify_hysing_acceleration_jump.py --angles 256 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/acceleration_jump_256.json
```
