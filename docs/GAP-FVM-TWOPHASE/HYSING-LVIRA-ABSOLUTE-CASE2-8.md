# 在完整气泡上升工况中如何检验绝对残差界面重构？

在 1 × 2 m 的槽中，把直径 0.5 m 的气泡置于 (0.5,0.5) m，从静止推进至 3 s。液气密度为 1000 与 1 kg/m³，动力黏度为 10 与 0.1 Pa·s，重力加速度 0.98 m/s²，界面张力 1.96 N/m。每直径 8 格，采用 RT0 毛细力、已解析供体曲率与绝对残差 LVIRA 输运。速度随时间对比 TP2D、FreeLIFE、MooNMD；终态裙部取 y<0.8125 m，按面积对称差评价。另用长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 作为参考量，独立推进到同一物理终点。

```text
同一静止气泡 → SI 轨迹 → 速度曲线与 3 s 裙部 → 三组外部参考
            ↘ 换算单位重新求解 → 换回 SI → 场与压力基准核对
```

| 观测 | 结果 |
|---|---:|
| 上升速度对三组均值 RMS (mm/s) | 12.856545 |
| 三组参考速度自身的 RMS 分散 (mm/s) | 2.240851 |
| 裙部平均面积对称差 (cm²) | 183.349501 |
| 固定预测气量时的最小平均裙部面积对称差 (cm²) | 154.553377 |
| SI 与换算单位的接受步数 | 775 / 774 |
| 3 s 去空间均值后最大压差 (Pa) | 16.505715 |
| 3 s 最大气液分数差 | 0.11927107 |

速度与形状对照用于评价这个粗网格的物理解；单位对照用于评价实现对换算的敏感性。重复两次得到相同的轨迹、外部评分与单位复算。

三组计算均使用已解析供体曲率与相同的独立外部参考，Youngs 和 ELVIRA 的完整轨迹取自已有求解器归档，按相同命令重新评分。

| 同工况的输运法向 | 速度 RMS (mm/s) | 裙部面积对称差 (cm²) |
|---|---:|---:|
| Youngs | 16.407492 | 176.932611 |
| ELVIRA | 13.224637 | 190.069106 |
| 绝对残差 LVIRA | 12.856545 | 183.349501 |

```bash
git checkout a70e51e960b2625203552269e81a95e27235bf98
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
args=(--case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira_l1)
python scripts/verify_hysing_bounded_shape.py "$ref" "${args[@]}" --include-terminal-field >/tmp/history.json
python scripts/compare_hysing_jump_consensus.py "$ref" /tmp/history.json >/tmp/score.json
python scripts/verify_rt0_independent_clocks.py "${args[@]}" --duration 3 --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge >/tmp/units.json
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_history_8.json" >/tmp/youngs.json
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/rt0_capillary_resolved_face_elvira_history_8.json" >/tmp/elvira.json
jq -s 'add' /tmp/{youngs,elvira}.json >/tmp/controls.json
for kind in history score units controls; do diff -u "$d/case2_lvira_absolute_8_$kind.json" "/tmp/$kind.json"; done
python -m pytest -q tests/test_vof_elvira.py
```

[完整轨迹与终态场](artifacts/leg_hysing/case2_lvira_absolute_8_history.json) · [独立评分](artifacts/leg_hysing/case2_lvira_absolute_8_score.json) · [参考量与跨单位误差](artifacts/leg_hysing/case2_lvira_absolute_8_units.json) · [Youngs 与 ELVIRA 同工况对照](artifacts/leg_hysing/case2_lvira_absolute_8_controls.json)

[哪些参考量的改变会带来可测的气泡场偏差？](HYSING-LVIRA-UNIT-SCALES-8.md)
