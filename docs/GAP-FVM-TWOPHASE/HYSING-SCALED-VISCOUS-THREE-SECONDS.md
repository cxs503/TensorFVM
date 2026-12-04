# 放宽黏性步长后，三秒内的气泡速度和裙部形状如何变化？

沿用工况二 RT0 压力、Youngs 输运和局部圆弧曲率延拓。对每直径 8、16 格的整槽，从静止独立运行到 3 s。与原步长规则比较时只改变黏性上界估计，采用四次正对角缩放。记录每个接受步的轨迹和末态液体体积分数。

速度指标在 0.01–3 s 积分，参照 TP2D、FreeLIFE、MooNMD 的逐时平均速度。形状指标在 3 s 对 y < 13/16 m 的裙部求面积对称差，再对三组独立轮廓取平均。每一组历史和积分结果都从两次独立计算核对。

练习：比较同一格数下两种步长规则的接受步数、速度 RMS 和裙部面积差。步数只计数值推进；每步额外的上界估算也消耗计算时间。

| 每直径格数 | 迭代数 | 接受步数 | 速度 RMS (mm/s) | 裙部面积差 (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 0 | 767 | 16.407492 | 176.932611 |
| 8 | 4 | 665 | 16.202772 | 176.595969 |
| 16 | 0 | 3005 | 4.062000 | 54.849057 |
| 16 | 4 | 2599 | 4.090789 | 59.207702 |

三项相加得到上表的平均裙部对称面积差。参考分歧下限由三组轮廓直接给出。固定模拟气体总面积后下限的增量，表示面积偏差的代价；其余部分来自气体在裙部的位置。

| 每直径格数 | 迭代数 | 参考分歧下限 (cm²) | 总面积偏差代价 (cm²) | 固定面积的位置误差 (cm²) |
|---:|---:|---:|---:|---:|
| 8 | 0 | 27.861583 | 117.743254 | 31.327775 |
| 8 | 4 | 27.861583 | 115.558674 | 33.175713 |
| 16 | 0 | 27.861583 | 8.046763 | 18.940712 |
| 16 | 4 | 27.861583 | 8.054041 | 23.292079 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 8 --model rt0_capillary --case 2 --face-curvature height_circular_resolved_extension --viscous-bound-iterations 4 --include-terminal-field --check-against "$d/case2_scaled_viscous_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_scaled_viscous_history_8.json" --check-against "$d/case2_scaled_viscous_score_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --cells 16 --model rt0_capillary --case 2 --face-curvature height_circular_resolved_extension --viscous-bound-iterations 4 --include-terminal-field --check-against "$d/case2_scaled_viscous_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_scaled_viscous_history_16.json" --check-against "$d/case2_scaled_viscous_score_16.json"
```

[case2_scaled_viscous_three_second_comparison](artifacts/leg_hysing/case2_scaled_viscous_three_second_comparison.json) · [case2_scaled_viscous_history_8](artifacts/leg_hysing/case2_scaled_viscous_history_8.json) · [case2_scaled_viscous_score_8](artifacts/leg_hysing/case2_scaled_viscous_score_8.json) · [case2_scaled_viscous_history_16](artifacts/leg_hysing/case2_scaled_viscous_history_16.json) · [case2_scaled_viscous_score_16](artifacts/leg_hysing/case2_scaled_viscous_score_16.json)
