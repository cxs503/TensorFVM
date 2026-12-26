# 在气泡起步和后续变形阶段分别改变界面法向，误差会怎样变化？

采用 Hysing 工况二、每直径 16 格，在 1 m × 2 m 整槽内从静止推进 3 s。使用相同的 RT0 压力和圆弧曲率延拓，构造四个组合。初段与后段分别选择原 ELVIRA 的平方残差或绝对残差法向。

液相和气相密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，表面张力为 1.96 N/m，重力为 0.98 m/s²。取直径 D=0.5 m、参考速度 U=√(gD)=0.7 m/s，以液相密度定义的 Re=ρUD/μ=35，Eo=ρgD²/σ=125。换算压力的参考量为 ρU²=490 Pa。

以 1 s 为分界，在起点达到或超过 1 s 的第一个接受步开始时更换方法，完全保留当时的相场、速度、压力和扫掠次序。将切换前的全部步长和观测值与相同初段方法的独立全程基准逐项核对。实际切换时刻随两条自适应轨迹分别记录。

对 0.01–3 s 的上升速度计算相对 TP2D、FreeLIFE、MooNMD 三组逐时平均参考速度的 RMS，再对三秒末态低于 0.8125 m 的裙部计算平均面积对称差。固定一列的初段或后段方法，两行之差给出另一阶段换法的效果。每个组合的步长均由自身状态决定。

练习：分别从两种初始方法出发，计算将后段由平方残差改为绝对残差后裙部面积差的变化，再将两项变化相减，与下载数据的 interaction 对照。

在这一级网格上，只把 1 s 之后的残差改为绝对值，两种起步方法的裙部面积对称差分别增加 10.45 和 11.34 cm²。只改变起步方法时，两种后段方法下的变化分别为 -0.17 和 +0.72 cm²。后段方法对本例三秒裙部误差的影响较大。

| 初段 | 后段 | 实际切换 (s) | 相同前缀步数 | 总步数 | 速度 RMS (mm/s) | 裙部差 (cm²) | 固定面积位置误差 (cm²) |
|---|---|---:|---:|---:|---:|---:|---:|
| elvira | elvira | 全程相同 | — | 3006 | 4.09524 | 58.8597 | 22.8021 |
| elvira_l1 | elvira_l1 | 全程相同 | — | 3016 | 4.46993 | 70.0367 | 31.5236 |
| elvira | elvira_l1 | 1.0004927 | 988 | 3009 | 4.47539 | 69.3141 | 30.8166 |
| elvira_l1 | elvira | 1.0006052 | 995 | 3013 | 4.09777 | 58.6924 | 22.5142 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_transport_switch.py "$ref" "$d/rt0_capillary_resolved_face_elvira_history_16.json" --switch-time 1 --check-against "$d/case2_switch_from_elvira_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_switch_from_elvira_history_16.json" --check-against "$d/case2_switch_from_elvira_score_16.json"
python scripts/verify_hysing_transport_switch.py "$ref" "$d/case2_elvira_l1_history_16.json" --switch-time 1 --check-against "$d/case2_switch_from_elvira_l1_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_switch_from_elvira_l1_history_16.json" --check-against "$d/case2_switch_from_elvira_l1_score_16.json"
```

[四组合及交互量](artifacts/leg_hysing/case2_early_late_elvira_residual_16.json) · [全程残差和单位时钟对照](HYSING-CASE2-ELVIRA-RESIDUAL.md)
