# 在相同气泡工况下，改变 ELVIRA 的残差如何影响速度、裙部和单位一致性？

每气泡直径 16 格，1 m × 2 m 水槽，Hysing 工况二。两组均由静止圆形气泡推进三秒，采用相同 RT0 压力和局部圆弧曲率延拓，只改变输运重构中 ELVIRA 候选平面的评分。

液相和气相密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，表面张力为 1.96 N/m，重力为 0.98 m/s²。取直径 D=0.5 m、参考速度 U=√(gD)=0.7 m/s，以液相密度定义的 Re=ρUD/μ=35，Eo=ρgD²/σ=125。换算压力的参考量为 ρU²=490 Pa。

用 TP2D、FreeLIFE、MooNMD 在 0.01–3 s 的逐时平均速度评价速度 RMS。终态以同一种 Youngs 观察重构测量低于 0.8125 m 的裙部，对三条独立轮廓计算平均面积对称差。固定模拟气体面积后仍多出的误差反映裙部的位置分布。

单位一致性另外用固定的 SI 材料系数装配。两套计算各自选择接受步长，到相同的三秒终点，将气泡单位（0.5 m、0.7 m/s、1000 kg/m³）的压力换回 Pa，去除全场均值后求与 SI 计算的最大差。

练习：分别计算改用绝对残差后的三项变化，观察解析单邻格扰动的角度 RMS 改善能否同时改善耦合工况的速度、裙部和跨单位压力。

逐行先核对气体总量，再将同一高度内的横向错位与单元内部轮廓差分开。第二表每行的三个面积相加，得到该输运方法相对该参考轮廓的总对称差。

最后一表把速度、质心和圆度按物理时间分三段，在所有参考与两种计算各自的时间节点上做分段线性积分。各时段的均方误差乘以时长再相加，应恢复全程的平方误差积分。

| 残差 | SI 轨迹步数 | 速度 RMS (mm/s) | 裙部面积对称差 (cm²) | 固定面积位置误差 (cm²) | 两套单位最大压差 (Pa) |
|---|---:|---:|---:|---:|---:|
| elvira | 3006 | 4.095238 | 58.85969 | 22.80211 | 0.0003735258 |
| elvira_l1 | 3016 | 4.469929 | 70.03674 | 31.52359 | 2.699376e-05 |

| 评分 | 参考 | 每行气量误差 (cm²) | 行内横向位置误差 (cm²) | 单元内误差 (cm²) |
|---|---|---:|---:|---:|
| elvira | TP2D | 35.0426 | 0.0290129 | 1.50147 |
| elvira | FreeLIFE | 35.0851 | 28.1364 | 17.7608 |
| elvira | MooNMD | 48.7151 | 8.44722 | 1.86136 |
| elvira_l1 | TP2D | 50.8933 | 1.61329e-12 | 1.48075 |
| elvira_l1 | FreeLIFE | 43.37 | 29.4543 | 18.8326 |
| elvira_l1 | MooNMD | 50.6829 | 9.70333 | 5.69297 |

| 评分 | 时段 (s) | 速度 RMS (mm/s) | 质心 RMS (mm) | 圆度 RMS |
|---|---|---:|---:|---:|
| elvira | 0.01–1 | 2.9878 | 1.89423 | 0.006828 |
| elvira | 1–2 | 4.24448 | 4.59753 | 0.0438041 |
| elvira | 2–3 | 4.82617 | 8.12275 | 0.282567 |
| elvira_l1 | 0.01–1 | 3.01167 | 1.86155 | 0.00679716 |
| elvira_l1 | 1–2 | 4.71394 | 4.37054 | 0.0465642 |
| elvira_l1 | 2–3 | 5.34231 | 6.57186 | 0.286507 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction elvira_l1 --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_l1_history_16.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_l1_history_16.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_l1_score_16.json
for m in elvira elvira_l1; do python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --density-unit 1000 --length-unit .5 --velocity-unit .7 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --transport-reconstruction "$m" --pressure-gauge --pressure-regions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_residual_units_16.json; done
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/rt0_capillary_resolved_face_elvira_history_16.json" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_l1_history_16.json --split-at 1 2
python -c 'import json,sys; print(json.dumps(next(r["skirt_placement"] for r in json.load(open(sys.argv[1])) if r["method"]=="elvira_l1")))' docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_residual_comparison_16.json > /tmp/hysing-elvira-l1-placement-reference.json
python scripts/verify_hysing_skirt_placement.py measure "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_elvira_l1_history_16.json --height-profile --check-against /tmp/hysing-elvira-l1-placement-reference.json
```

[相同逐格气量的独立轮廓重建](HYSING-REFERENCE-NORMAL-RECONSTRUCTION.md) · [规定速度平移的输运对照](HYSING-REFERENCE-SHAPE-TRANSLATION.md)

[绝对残差全轨迹](artifacts/leg_hysing/case2_elvira_l1_history_16.json) · [三组外部参考误差](artifacts/leg_hysing/case2_elvira_l1_score_16.json) · [单位复验](artifacts/leg_hysing/case2_elvira_residual_units_16.json) · [两种评分的总表](artifacts/leg_hysing/case2_elvira_residual_comparison_16.json)
