# Grid sensitivity of bounded Case 2 pressure, speed and skirt area

Repeat the [full-tank three-second benchmark](HYSING-BOUNDED-PRESSURE-SKIRT-8.md) at 16 cells per diameter using identical physical inputs and both pressure models. Each SI shape run uses its own stable step; the independent paired conversion test applies the same SI time increment to both copies. Restart each fine run from rest and reproduce its archive. Integrate velocity errors over 0.01–3 s and intersect the final gas reconstructions with the same three external outlines.

| Cells/diameter | Group | Arithmetic RMS (mm/s) | Constrained RMS (mm/s) | Arithmetic skirt difference (cm²) | Constrained skirt difference (cm²) |
|---:|---|---:|---:|---:|---:|
| 8 | TP2D | 23.4373 | 6.9912 | 257.4936 | 25.6843 |
| 8 | FreeLIFE | 19.8368 | 6.0830 | 250.6079 | 55.3586 |
| 8 | MooNMD | 21.2388 | 4.9943 | 221.8062 | 25.6301 |
| 16 | TP2D | 5.7841 | 4.5195 | 45.8596 | 22.0528 |
| 16 | FreeLIFE | 4.9223 | 8.1078 | 97.0422 | 51.9068 |
| 16 | MooNMD | 4.2113 | 5.3322 | 70.1750 | 22.0310 |

At 16 cells per diameter the bounded unit gate is False. Peak discrepancies are 0.371398 in fraction, 0.311024 m/s and 6113.87 Pa. Both resolutions are coarse. Each group supplies its own independent numerical reference.

[bounded_case2_grid_comparison](artifacts/leg_hysing/bounded_case2_grid_comparison.json) · [bounded_case2_density_16](artifacts/leg_hysing/bounded_case2_density_16.json) · [bounded_case2_shape_16_arithmetic](artifacts/leg_hysing/bounded_case2_shape_16_arithmetic.json) · [bounded_case2_shape_16_plic_bounded](artifacts/leg_hysing/bounded_case2_shape_16_plic_bounded.json)

Use the [pinned reference checkout](HYSING-FEATFLOW-GRID.md) and Bash from the solver root.

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=reference-ff/src/assets/files/bubble2
for n in 8 16; do for m in arithmetic plic_bounded; do python scripts/verify_hysing_bounded_shape.py "$ref" --cells "$n" --model "$m" --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/bounded_case2_shape_${n}_${m}.json" >/dev/null || exit 1; done; python scripts/verify_hysing_moving_pressure.py "$ref" --duration 3 --cells "$n" --model plic_bounded --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/bounded_case2_density_${n}.json" >/dev/null || exit 1; done
python scripts/compare_hysing_bounded_grids.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --grids 8 16 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/bounded_case2_grid_comparison.json
```
