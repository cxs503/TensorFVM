# 高 Weber 数持续多久？复算 Hysing 工况二的完整三秒轨迹

无滑移上下壁、自由滑移侧壁，封闭 1 × 2 m 槽，重力 0.98 m/s²，初始气泡直径 0.5 m。液气密度为 1000/1 kg/m³，动力黏度为 10/0.1 Pa·s，表面张力为 1.96 N/m。对归档的 32、48 格/直径 RT0 毛细压力、Youngs 输运与高度函数曲率轨迹，用气相平均速度计算液相 Weber 数，考察 0–3 s。

令 K=ρD/σ。相邻时刻速度 a 和 b 按线性插值，We 的时间积分恰为 KΔt(a²+ab+b²)/3。另用两点 Gauss 积分核对。阈值统计求速度与 ±√(We/K) 的交点，把每个区间严格超过阈值的时长相加。We=15 是本例选择的近峰值诊断阈值。FreeLIFE 与 MooNMD 的首个公开样本分别在 0.003125 和 0.004336477 s，以基准规定的静止初态补齐到零时刻；各组在 3 s 截止。

| 轨迹 | 三秒平均 We | 峰值 We | 首次进入 We>15 (s) | 最终离开 We>15 (s) | 累计 We>15 (s) |
|---|---:|---:|---:|---:|---:|
| TP2D | 12.37517 | 16.25108 | 0.57303 | 2.10945 | 0.50002 |
| FreeLIFE | 12.01143 | 16.12641 | 0.57853 | 2.04438 | 0.46104 |
| MooNMD | 12.07768 | 15.97171 | 0.58782 | 0.92983 | 0.34201 |
| 32 格/直径 | 12.11602 | 16.01730 | 0.57286 | 0.91717 | 0.34431 |
| 48 格/直径 | 12.02091 | 15.96827 | 0.58027 | 0.91368 | 0.33341 |

48 格的三秒平均值落在三组参考范围内，We>15 的累计时长却比最短参考少约 0.00860 s。32 格的累计值落在参考范围内。两档网格的证据不足以估计收敛阶。完整 JSON 还给出 We>1 的时长和相对各组的带符号偏差。

以下命令读取两份已归档的求解轨迹，复算独立参考与完整时间序列的诊断量。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_weber_history.py ff-angular/src/assets/files/bubble2 "$d/case2_transport_youngs_history_32.json" "$d/case2_transport_youngs_history_48.json" > /tmp/weber-history.json
diff -u "$d/case2_weber_history.json" /tmp/weber-history.json
```

[逐组误差与源数据哈希](artifacts/leg_hysing/case2_weber_history.json) · [Hysing 原文](https://doi.org/10.1002/fld.1934)
