# 两套单位共同限制时间步后，Hysing 气泡的末态压差还有多大？

采用 Hysing 工况二，每直径 8 格。SI 和换算单位使用相同的初始条件与 RT0 毛细力，分别保留自己的相场、速度和压力，从静止算到 3 s。换算使用长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³，压力单位为 490 Pa。精确单位变换的参照值是同一位置和物理时刻的场差为零。

每步都把两条轨迹各自的稳定步长换成秒，取较小值，再分别按该步长的 100% 和 50% 运行。在最后一步截断到 3 s，逐步核对两个时钟与两侧的步长限制。每隔约 0.25 s 记录空间最大压差、去均值压差、面速度差和相分数差。

用同一通量更新的两行比较时间步敏感性，再在同一步长比例下比较两种通量更新。速度与相分数的终值差反映物理状态的分离程度。此对照检验单位一致性；外部速度和轮廓评分见本工况从静止推进的基准。

| 通量 | 步长比例 | 步数 | 最大时钟差 (s) | 末态最大压差 (Pa) | 去均值最大压差 (Pa) | 面速度差 (m/s) | 相分数差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原更新 | 100% | 767 | 7.55e-15 | 1.0323e-06 | 1.0323e-06 | 1.10359e-08 | 1.44769e-08 |
| 原更新 | 50% | 1534 | 7.99e-15 | 1.62424e-06 | 1.62424e-06 | 3.55453e-09 | 1.73506e-08 |
| 互补通量 | 100% | 767 | 4e-15 | 1.82185 | 1.82185 | 0.00183897 | 0.00490045 |
| 互补通量 | 50% | 1534 | 3.77e-15 | 1.20343e-06 | 1.20343e-06 | 1.00308e-08 | 2.45328e-08 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_joint_stable_clock.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_joint_stable_clock.json
```

[逐窗口状态差](artifacts/leg_hysing/hysing_joint_stable_clock.json) · [单侧步长重放](HYSING-COMPLEMENTARY-MATCHED-CLOCK.md) · [独立参考评分](HYSING-COMPLEMENTARY-SPLIT-8.md)
