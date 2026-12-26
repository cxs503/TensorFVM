# 每直径 16 格时，让两套单位走同一个物理时间步会怎样？

Hysing 工况二，槽宽 1 m、高 2 m，初始泡径 0.5 m，以每直径 16 格从静止计算到 3 s。使用修正法向的绝对残差 LVIRA、已解析供体曲率和 RT0 毛细力。长度、速度、密度参考量分别为 0.5 m、0.7 m/s、1000 kg/m³。速度、时间和压力还原因子分别为 0.7 m/s、0.5/0.7 s 和 490 Pa。

独立时钟中每套单位各自选择稳定步长。在共享时钟实验中，每步将两个稳定上限换回秒，取它们和剩余物理时长的最小值，再换成各自的数值时间步。各自的流场、界面重构和压力求解仍分别演化。单位一致的理想参考为同一物理时刻的场差零。最大压差先减去两场压差的空间均值。

| 时间步选择 | SI / 换算步数 | 最大液相分数差 | 最大速度分量差 (m/s) | 去均值最大压差 (Pa) |
|---|---:|---:|---:|---:|
| 独立 | 3021 / 3021 | 0.016838018 | 0.0071889447 | 7.4482421 |
| 共享 | 3021 / 3021 | 3.0742643e-07 | 1.3549577e-06 | 0.00014161499 |

共享时钟物理时间的最大差为 1.021e-14 s；实际步长除以两侧各自稳定上限的最大值为 1。改变时间步也会改变离散轨迹。表中的差异是对照试验的结果，不能将两行的差直接解释为时钟误差在物理误差中的占比。

## 复现

在仓库根目录运行。共享轨迹重复两次，12 个采样点及终态逐字节一致。原始 Youngs 全步长回归亦与既有归档完全一致。

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
jq '[.shared]' "$d/case2_lvira_common_clock_16.json" >/tmp/shared-expected.json
python scripts/verify_hysing_joint_stable_clock.py --cells 16 --reconstruction lvira_l1 --flux standard --fraction 1 --check-against /tmp/shared-expected.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira_l1 --duration 3 --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge
```

[两种时钟的原始结果](artifacts/leg_hysing/case2_lvira_common_clock_16.json) · [三组独立物理参考](HYSING-LVIRA-COVARIANCE-CASE2-16.md)
