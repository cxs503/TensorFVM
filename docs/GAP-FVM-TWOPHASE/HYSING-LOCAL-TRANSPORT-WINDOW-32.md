# Hysing 工况二每直径 32 格：只在第二速度峰附近改变界面重构

工况为 1 × 2 m 槽内的静止气泡，直径 0.5 m，中心在 (0.5, 0.5) m。液气密度 1000/1 kg/m³，动力黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。计算使用每直径 32 格、RT0 毛细力模型和同一曲率。对照从头到尾用 Youngs，试验仅将接受步起点在 [1.75,2) s 的界面输运重构改为 ELVIRA。

前 6892 步的时刻和全部已存观测与对照一致。实际切换和恢复的步起点为 1.750073547 和 2.000104204 s，中间共 986 步。恢复后相场和速度从试验状态继续演化。

速度参照 TP2D、FreeLIFE、MooNMD 三组轨迹。所有平均速度偏差均以 mm/s 表示，窗口端点按物理时刻线性插值。

| 时间窗 (s) | 对照 | 试验 | 试验减对照 |
|---|---:|---:|---:|
| 0.01–1.75 | -0.5379 | -0.5379 | +0.0000 |
| 1.75–2 | -2.9488 | -2.8972 | +0.0516 |
| 2–2.25 | -3.2953 | -3.0272 | +0.2681 |
| 2.25–3 | +2.5082 | +2.7428 | +0.2346 |

切换窗内平均速度偏差由 -2.9488 变为 -2.8972 mm/s。恢复后的 2–2.25 s，试验减对照的平均速度为 +0.2681 mm/s。3 s 时 y<0.8125 m 裙部与三组公开轮廓的平均对称差由 38.1649 变为 36.9608 cm²。

两次从静止运行的轨迹及评分一致。

[接受步轨迹及参考摘要](artifacts/leg_hysing/case2_local_transport_history_32.json) · [时间窗误差](artifacts/leg_hysing/case2_local_transport_budget_32.json) · [裙部评分](artifacts/leg_hysing/case2_local_transport_score_32.json)

[独立参考数据](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

### 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_transport_switch.py "$ref" "$d/case2_transport_youngs_history_32.json" --switch-time 1.75 --restore-time 2 --check-against "$d/case2_local_transport_history_32.json"
python scripts/verify_hysing_trajectory_spread.py "$ref" "$d/case2_transport_youngs_history_32.json" "$d/case2_local_transport_history_32.json" --split-at 1.75 2 2.25 --speed-components --check-against "$d/case2_local_transport_budget_32.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_local_transport_history_32.json" --check-against "$d/case2_local_transport_score_32.json"
python -m pytest -q tests/test_hysing_transport_window.py
```
