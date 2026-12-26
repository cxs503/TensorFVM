# 在 SI 中估计稳定步长，能否减少两套单位下的气泡压力差？

分别用计算单位和 SI 估计显式 RT0 毛细力求解器的稳定步长。启用 --si-step-estimator 和 --canonical-material-units 时，仅把本轨迹的网格间距、面速度及材料换算成 SI，用计算所得的秒数除以该轨迹的时间单位。两条轨迹各自更新体积分数、压力与速度，并各自选择下一步。

固定界面时，对 Hysing 两个标准工况各取每直径 8、16 格，采用离散流函数的旋度构造无散面速度，将峰值设为 0、0.35、8 m/s。以 SI 的黏性衰减率与网格间距独立组合对流和黏性约束，再与毛细步长取最小值。用 SI、气泡单位及自定义单位（0.37 m、0.43 m/s、823 kg/m³）分别复核。每种固定场使用四次正对角缩放。

动态对照采用每直径 8 格、工况二、Youngs 输运、圆弧曲率延拓，从静止到 3 s。两套单位分别是 SI 和气泡单位（0.5 m、0.7 m/s、1000 kg/m³）。使用相同 SI 材料，分别测试原黏性上界和四次缩放上界。最大空间压差先转为 Pa 再减去全场平均差；压力误差记录保留了逐区平方和。

练习：在相同黏性上界下，比较两种时钟的最大同序时刻差与末态速度、压力差。固定场的量纲检查和三秒轨迹的误差积累分别读取。

| 工况 | 每直径格数 | 静止候选 (ms) | 0.35 m/s 候选 (ms) | 8 m/s 候选 (ms) | 三种速度及三套单位最大相对差 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 19.9121 | 19.9121 | 2.93703 | 1.48e-16 |
| 1 | 16 | 7.03999 | 7.03999 | 1.38516 | 1.23e-16 |
| 2 | 8 | 4.91686 | 4.6002 | 1.91065 | 0 |
| 2 | 16 | 1.22069 | 1.18035 | 0.685303 | 0 |

| 黏性迭代次数 | 估计步长的单位 | SI / 气泡单位步数 | 同序时刻最大差 (s) | 最大速度差 (m/s) | 去均值最大压差 (Pa) |
|---:|---|---:|---:|---:|---:|
| 0 | 各自计算单位 | 767 / 767 | 1.70586e-09 | 2.06573e-08 | 2.0796e-06 |
| 0 | SI | 767 / 767 | 8.25796e-07 | 8.85738e-06 | 0.0011573 |
| 4 | 各自计算单位 | 665 / 665 | 3.83869e-09 | 9.22228e-08 | 2.15669e-05 |
| 4 | SI | 665 / 665 | 1.3252e-09 | 4.24598e-08 | 5.80777e-06 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_si_step_estimator.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case_si_step_estimator_frozen.json
for n in 0 4; do for units in computational si; do opts=(); if [[ "$units" == si ]]; then opts+=(--si-step-estimator); fi; python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --length-unit .5 --velocity-unit .7 --density-unit 1000 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --pressure-gauge --pressure-regions --viscous-bound-iterations "$n" "${opts[@]}" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_si_step_estimator_independent_8.json; done; done
```

[冻结场逐项核对](artifacts/leg_hysing/case_si_step_estimator_frozen.json) · [四次动态配对](artifacts/leg_hysing/case2_si_step_estimator_independent_8.json) · [独立速度与形状参考](HYSING-SCALED-VISCOUS-THREE-SECONDS.md)
