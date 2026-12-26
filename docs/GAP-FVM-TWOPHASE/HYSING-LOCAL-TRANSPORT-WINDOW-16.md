# Hysing 工况二每直径 16 格：只在第二速度峰附近改变界面重构

工况为 1 × 2 m 槽内的静止气泡，直径 0.5 m，中心在 (0.5, 0.5) m。液气密度 1000/1 kg/m³，动力黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。计算使用每直径 16 格、RT0 毛细力模型和同一曲率。对照从头到尾用 Youngs，试验仅将接受步起点在 [1.75,2) s 的界面输运重构改为 ELVIRA。

前 1737 步的时刻和全部已存观测与对照一致。实际切换和恢复的步起点为 1.750192161 和 2.000695639 s，中间共 254 步。恢复后相场和速度从试验状态继续演化。

速度参照 TP2D、FreeLIFE、MooNMD 三组轨迹。所有平均速度偏差均以 mm/s 表示，窗口端点按物理时刻线性插值。

| 时间窗 (s) | 对照 | 试验 | 试验减对照 |
|---|---:|---:|---:|
| 0.01–1.75 | +1.1613 | +1.1613 | +0.0000 |
| 1.75–2 | -5.2780 | -5.1441 | +0.1338 |
| 2–2.25 | -6.5699 | -6.4242 | +0.1458 |
| 2.25–3 | +2.0941 | +2.3242 | +0.2302 |

切换窗内平均速度偏差由 -5.2780 变为 -5.1441 mm/s。恢复后的 2–2.25 s，试验减对照的平均速度为 +0.1458 mm/s。3 s 时 y<0.8125 m 裙部与三组公开轮廓的平均对称差由 54.8491 变为 63.9506 cm²。

两次从静止运行的轨迹及评分一致。

[接受步轨迹及参考摘要](artifacts/leg_hysing/case2_local_transport_history_16.json) · [时间窗误差](artifacts/leg_hysing/case2_local_transport_budget_16.json) · [裙部评分](artifacts/leg_hysing/case2_local_transport_score_16.json)

[独立参考数据](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

### 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_transport_switch.py "$ref" "$d/rt0_capillary_resolved_face_history_16.json" --switch-time 1.75 --restore-time 2 --check-against "$d/case2_local_transport_history_16.json"
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/rt0_capillary_resolved_face_history_16.json" "$d/case2_local_transport_history_16.json" --split-at 1.75 2 2.25 --speed-components --check-against "$d/case2_local_transport_budget_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_local_transport_history_16.json" --check-against "$d/case2_local_transport_score_16.json"
python -m pytest -q tests/test_hysing_transport_window.py
```
