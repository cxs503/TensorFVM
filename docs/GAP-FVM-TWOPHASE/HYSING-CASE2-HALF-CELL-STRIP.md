# Case 2 on a half-cell pressure strip

Use the original Hysing Case 2 tank and material parameters. Reflect the right symmetry boundary. Starting from the quiescent disk, change only the pressure-face mass from the arithmetic rule to a half-cell or full-cell transverse strip. Independently run through 3 s on both grids. Compare the time-integrated rise-speed RMS against the three original reference groups over 0.01–3 s, and the terminal skirt against their polygons. Use two integration partitions to reproduce the reference-area calculation.

| Cells/diameter | Rule | Speed RMS (mm/s) | Skirt difference (cm²) | Skirt excess at fixed area (cm²) |
|---:|---|---:|---:|---:|
| 24 | arithmetic | 2.3815 | 47.5947 | 13.5674 |
| 24 | 0.5 | 3.9785 | 57.4038 | 24.0186 |
| 24 | 1.0 | 2.7800 | 55.3560 | 23.1224 |
| 48 | arithmetic | 2.9248 | 33.9491 | 3.7529 |
| 48 | 0.5 | 7.0272 | 34.0700 | 2.7646 |
| 48 | 1.0 | 3.7331 | 33.1990 | 1.6032 |

[Reference provenance and control runs](HYSING-REFERENCE-L1-SPREAD.md) · [Polygon measurements](artifacts/leg_hysing/case2_halfwidth_polygon.json) · [Trajectory measurements](artifacts/leg_hysing/case2_halfwidth_velocity.json)

```bash
git clone https://github.com/rmuenste/ff-angular.git reference-ff
git -C reference-ff checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for n in 24 48; do
  python scripts/verify_hysing_pressure_link_history.py reference-ff/src/assets/files/bubble2 --case 2 --mirrored-half --cpd "$n" --end 3 --terminal-shape --pressure-link-width .5 --check-against "$d/half_tank_case2_halfwidth$n.json" >/dev/null || exit 1
done
```
