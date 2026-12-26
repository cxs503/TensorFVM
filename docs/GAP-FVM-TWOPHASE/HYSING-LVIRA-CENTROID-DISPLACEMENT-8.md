# 气泡重心走了多远？用速度积分核对 Hysing 的位移

Hysing 工况二，槽宽 1 m、高 2 m，初始泡径 0.5 m，每直径 8 格。对比绝对残差 LVIRA 法向对称性修正前后的两次完整轨迹。两者都采用 RT0 毛细力及已解析供体曲率。三组公开参考为 TP2D、FreeLIFE 和 MooNMD。为使五条曲线覆盖同一时段，从 0.01 s 起算到 3 s。

计算两种位移：重心高度在窗末与窗初之差 Δy，以及同一时窗内气相平均竖直速度的梯形积分 I。在窗边界对各自的原始时钟线性插值，不同轨迹可有不同时间步。下表统一用毫米，最后一列保留 Δy−I 的符号。连续守恒输运在边界无气相通量时满足重心速度等于气相平均速度；离散采样和离散输运均可使两种报告值有差异。

| 轨迹 | 重心位移 Δy (mm) | 速度积分 I (mm) | Δy−I (mm) |
|---|---:|---:|---:|
| TP2D | 638.0016 | 645.1200 | -7.1184 |
| FreeLIFE | 624.8599 | 635.1699 | -10.3101 |
| MooNMD | 637.6677 | 637.3998 | +0.2679 |
| 初版 LVIRA | 635.0510 | 627.5600 | +7.4910 |
| 对称性修正后 | 632.9612 | 626.3823 | +6.5789 |

| 时间窗 (s) | 初版 Δy−I (mm) | 修正后 Δy−I (mm) |
|---|---:|---:|
| 0.01–0.75 | -0.8610 | -0.7964 |
| 0.75–1.5 | +1.0917 | +1.0532 |
| 1.5–2.25 | +7.4071 | +7.2704 |
| 2.25–3 | -0.1468 | -0.9484 |

两个版本最大的正差都出现在 1.5–2.25 s。修正后全程差从 +7.4910 降到 +6.5789 mm，其中最后一个窗的负差增大。三组参考自身也存在 −10.3101 到 +0.2679 mm 的差异。要判断速度曲线对文献的精度，还需比较完整曲线，而非只看这项位移差。

## 复现

在求解器仓库根目录运行。程序核对三份参考文件的 SHA-256，并验证每条轨迹各窗位移、积分及其差均能恢复全程值。对来自两次独立计算的输入分别执行，结果逐字节一致。JSON 的 runs 数组依次对应初版、修正后。

```bash
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_centroid_speed_windows.py ff-angular/src/assets/files/bubble2 "$d/case2_lvira_absolute_8_history.json" "$d/case2_lvira_covariance_history_8.json" --check-against "$d/case2_lvira_centroid_displacement_8.json"
```

[独立参考、分窗数据和 SHA-256](artifacts/leg_hysing/case2_lvira_centroid_displacement_8.json) · [速度与裙部误差](HYSING-LVIRA-COVARIANCE-CASE2-8.md)
