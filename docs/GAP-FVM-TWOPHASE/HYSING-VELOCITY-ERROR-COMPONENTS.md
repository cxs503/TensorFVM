# Hysing 工况二的晚段速度误差来自均值、波动幅值还是曲线形状？

在 1 × 2 m 槽内，直径 0.5 m 的气泡从 (0.5, 0.5) m 处静止上升。液气密度为 1000/1 kg/m³，动力黏度为 10/0.1 Pa·s，重力为 0.98 m/s²，表面张力为 1.96 N/m。用相同物理时刻比较五条已归档轨迹和 TP2D、FreeLIFE、MooNMD 三组公开速度。比较从三组参考均覆盖的 0.01 s 开始。

各窗按时间积分得到速度均值 μ 和标准差 σ。记 B=μ计算−μ参考，A=σ计算−σ参考。两条曲线分别减均值并除以自身标准差得到 f 和 g，形状项 H²=σ计算 σ参考〈(f−g)²〉。有 RMS²=B²+A²+H²。若任一速度恒定，取 H=0。形状项同时反映时间错位和变化趋势差异。各窗使用原始物理时刻，参考和计算均分段线性插值。

下表的参考为三组速度在同一物理时刻的算术均值。B 和 A 保留符号，所有速度量的单位为 mm/s。

| 重构与每直径格数 | 时间 (s) | B | A | H | RMS |
|---|---|---:|---:|---:|---:|
| Youngs 32 | 0.01–1.5 | -0.4068 | -0.6341 | 1.2217 | 1.4353 |
| Youngs 32 | 1.5–2.25 | -2.5213 | -1.4258 | 1.0691 | 3.0875 |
| Youngs 32 | 2.25–3 | 2.5082 | -1.1182 | 0.2176 | 2.7548 |
| Youngs 48 | 0.01–1.5 | -1.1526 | -0.8078 | 1.2224 | 1.8642 |
| Youngs 48 | 1.5–2.25 | -3.6251 | -0.6332 | 1.2698 | 3.8929 |
| Youngs 48 | 2.25–3 | 1.7005 | -0.7250 | 0.4389 | 1.9000 |
| ELVIRA 32 | 0.01–1.5 | -0.2736 | -0.5733 | 1.1282 | 1.2948 |
| ELVIRA 32 | 1.5–2.25 | -2.1345 | -1.5361 | 1.2956 | 2.9316 |
| ELVIRA 32 | 2.25–3 | 3.0086 | -1.1896 | 0.3471 | 3.2538 |
| LVIRA 32 | 0.01–1.5 | -0.2860 | -0.5787 | 1.1333 | 1.3042 |
| LVIRA 32 | 1.5–2.25 | -2.1551 | -1.5436 | 1.3211 | 2.9618 |
| LVIRA 32 | 2.25–3 | 2.9557 | -1.2024 | 0.3541 | 3.2105 |
| LVIRA 32，末秒步长减半 | 0.01–1.5 | -0.2860 | -0.5787 | 1.1333 | 1.3042 |
| LVIRA 32，末秒步长减半 | 1.5–2.25 | -2.1562 | -1.5440 | 1.3191 | 2.9619 |
| LVIRA 32，末秒步长减半 | 2.25–3 | 2.9330 | -1.1878 | 0.3513 | 3.1838 |

Youngs 从每直径 32 格加密到 48 格后，在 1.5–2.25 s 内平均速度偏差从 −2.5213 扩大到 −3.6251 mm/s。随后 2.25–3 s 的偏差变号，从 +2.5082 减至 +1.7005 mm/s。整段均值会抵消这两段相反的误差。32 格 LVIRA 将末秒步长减半后，两个晚段的均值偏差变化均小于 0.023 mm/s。

两次独立后处理输出逐字节相同。每个时窗的三项平方和都与对原始曲线差的独立积分相符。JSON 中给出所有输入轨迹摘要及逐组参考分解。

[原始分解结果](artifacts/leg_hysing/case2_velocity_error_components.json)

[独立参考数据](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

### 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_trajectory_spread.py ff-angular/src/assets/files/bubble2 "$d/case2_transport_youngs_history_32.json" "$d/case2_transport_youngs_history_48.json" "$d/case2_transport_elvira_history_32.json" "$d/case2_resolved_lvira_history_32.json" "$d/case2_lvira_late_half_history_32.json" --speed-components --split-at 1.5 2.25 --check-against "$d/case2_velocity_error_components.json"
python -m pytest -q tests/test_hysing_speed_components.py tests/test_hysing_speed_envelope.py
```
