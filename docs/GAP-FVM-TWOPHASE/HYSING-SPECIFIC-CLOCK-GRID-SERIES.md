# Grid dependence of Hysing Case 2 with independently selected steps

Use the full 1 × 2 m tank, the 0.5 m initial bubble diameter and three independent FEATFLOW time histories and polygons. Keep the conservative material momentum, height-parabola curvature, coupled RT0 viscous stress, liquid-density normalization and adaptive controller fixed. Run 8, 16 and 24 cells per diameter through 3 s. Reproduce every SI history and the independently stepped 1000 kg/m³ unit copy from rest.

Compare rise speed against the mean of TP2D, FreeLIFE and MooNMD over 0.01–3 s. At 3 s separate the average skirt symmetric difference into the reference floor, the excess from the simulated skirt area and the residual from its placement. The original reference digests and per-group errors are in each grid history.

| Cells/diameter | Speed RMS to mean (mm/s) | Reference RMS floor (mm/s) | Mean skirt difference (cm²) | Area penalty (cm²) | Placement excess (cm²) | Terminal velocity unit difference (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 14.3319 | 2.2409 | 172.964 | 109.021 | 36.082 | 0 |
| 16 | 4.7964 | 2.2409 | 59.164 | 9.615 | 21.687 | 0 |
| 24 | 3.5106 | 2.2409 | 55.456 | 4.140 | 23.455 | 0 |

[Reference-spread decomposition](artifacts/leg_hysing/specific_clock_grid_consensus.json) · [Independent clock endpoints](artifacts/leg_hysing/specific_clock_grid_endpoints.json)

```bash
python -m pip install -e '.[dev]'
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
for n in 8 16 24; do python scripts/verify_hysing_bounded_shape.py "$ref" --model rt0_specific_clock --relative-momentum --cells "$n" --check-against "docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_${n}.json" || exit 1; python scripts/verify_rt0_independent_clocks.py --model rt0_specific_clock --cells "$n" --duration 3 --density-unit 1000 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/specific_clock_grid_endpoints.json || exit 1; done
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_8.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_16.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/rt0_specific_clock_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/specific_clock_grid_consensus.json
```
