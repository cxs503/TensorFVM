# 网格加密后，SI 步长估计如何改变三秒末态的压力差？

采用 Hysing 工况二。把单位分别设为 SI 和气泡单位（0.5 m、0.7 m/s、1000 kg/m³），用相同材料、Youngs 界面输运和圆弧曲率延拓各自积分 3 s。两边独立选步长，将末态压力换成 Pa，相减后扣除全场平均差，再取绝对值最大值。

每直径取 8 格与 16 格。每个网格分别运行零次和四次黏性上界迭代，并比较原计算单位估计与 SI 估计。下表的比值小于 1 表示改用 SI 后，两条单位制轨迹的压力差减小。这个比值衡量单位一致性，速度与形状的物理精度另用外部参考核对。

练习：固定黏性迭代次数，比较加密前后的比值，再检查同一行两种算法各自的步数与最大同序时刻差。若只按时间步序号比较场，应先核对两条轨迹当步的物理时刻。

| 每直径格数 | 黏性迭代 | 原估计最大压差 (Pa) | SI 估计最大压差 (Pa) | SI / 原估计 |
|---:|---:|---:|---:|---:|
| 8 | 0 | 2.0796e-06 | 0.0011573 | 556.5 |
| 16 | 0 | 0.000107121 | 9.8688e-05 | 0.92127 |
| 8 | 4 | 2.15669e-05 | 5.80777e-06 | 0.26929 |
| 16 | 4 | 2.86006e-05 | 2.87604e-05 | 1.0056 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for count in 0 4; do for clock in computational si; do opts=(); if [[ "$clock" == si ]]; then opts+=(--si-step-estimator); fi; python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --length-unit .5 --velocity-unit .7 --density-unit 1000 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --pressure-gauge --pressure-regions --viscous-bound-iterations "$count" "${opts[@]}" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_si_clock_grid_16.json; done; done
```

[16 格数据](artifacts/leg_hysing/case2_si_clock_grid_16.json) · [8 格对照与冻结场参考](HYSING-SI-STEP-ESTIMATOR.md) · [独立速度与形状参考](HYSING-SCALED-VISCOUS-THREE-SECONDS.md)
