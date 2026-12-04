# Hysing 工况二：计算速度在多长时间内低于全部三组参考？

TP2D、FreeLIFE、MooNMD 各自给出不同时间节点上的气相平均上升速度。取三条曲线在同一物理时刻的最小值和最大值，就得到参考包络。它描述三组公开解的离散程度；时间积分使用各自发布的取样点。工况为 1 × 2 m 封闭槽内直径 0.5 m 的静止气泡，液气密度 1000/1 kg/m³、动力黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。

对每个接受步和每个外部样本做分段线性插值。合并全部时间节点，再把求解曲线和三条参考曲线之间的每个交点加入积分分段。FreeLIFE 与 MooNMD 从第一个正时刻开始记录，按规定的静止初态补足 t=0。分别积累低于全部参考、高于全部参考、位于包络内（含重合）的时长。区间端点误差为 a、b 时，平方误差积分为 Δt(a²+ab+b²)/3。包络内的超界误差取零。

| 重构 / 每直径格数 | 时间 (s) | 低于全部参考 (s) | 高于全部参考 (s) | 超界 RMS (mm/s) | 对三组均值 RMS (mm/s) |
|---|---|---:|---:|---:|---:|
| Youngs / 32 | 0–1.5 | 0.68895 | 0.44263 | 0.53215 | 1.43073 |
| Youngs / 32 | 1.5–3 | 0.31536 | 0.00000 | 0.91221 | 2.92590 |
| Youngs / 48 | 0–1.5 | 0.77978 | 0.00714 | 0.98308 | 1.85813 |
| Youngs / 48 | 1.5–3 | 0.62089 | 0.00000 | 1.18522 | 3.06307 |
| ELVIRA / 32 | 0–1.5 | 0.54701 | 0.44350 | 0.44051 | 1.29071 |
| ELVIRA / 32 | 1.5–3 | 0.27242 | 0.17421 | 0.85524 | 3.09693 |
| LVIRA / 32 | 0–1.5 | 0.56189 | 0.44299 | 0.44538 | 1.30012 |
| LVIRA / 32 | 1.5–3 | 0.28124 | 0.15960 | 0.87116 | 3.08869 |
| LVIRA / 32，末秒减半步长 | 0–1.5 | 0.56189 | 0.44299 | 0.44538 | 1.30012 |
| LVIRA / 32，末秒减半步长 | 1.5–3 | 0.28138 | 0.14442 | 0.87001 | 3.07487 |

1.5–3 s 内，Youngs 细化到 48 格后，低于全部三组参考的时间从 0.31536 增至 0.62089 s。32 格的 LVIRA 减半末秒步长后，超界 RMS 从 0.87116 变为 0.87001 mm/s。三组均值的 RMS 和超界 RMS 量化的是不同问题。JSON 还保留了逐组 RMS、参考分散度以及上、下偏差峰值。

以下命令复算五份已归档的真实求解轨迹，每份输入及参考数据的 SHA-256 均列在输出中。两次独立后处理的结果一致。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_speed_envelope.py ff-angular/src/assets/files/bubble2 "$d/case2_transport_youngs_history_32.json" "$d/case2_transport_youngs_history_48.json" "$d/case2_transport_elvira_history_32.json" "$d/case2_resolved_lvira_history_32.json" "$d/case2_lvira_late_half_history_32.json" > /tmp/envelope.json
diff -u "$d/case2_speed_envelope.json" /tmp/envelope.json
python -m pytest -q tests/test_hysing_speed_envelope.py
```

[完整误差归档](artifacts/leg_hysing/case2_speed_envelope.json) · [公开参考轨迹](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)
