# 在同一形心高度比较 Hysing 工况二的上升速度

1 × 2 m 密闭槽，初始圆泡直径 0.5 m、形心高 0.5 m，静止释放至 3 s。使用整槽 RT0 毛细力、已解析供体曲率和修正法向的 LVIRA。两种网格的 SI 轨迹均已独立重算两次。将形心高度与气相平均上升速度视为各自采样时间上的分段线性函数。对每条曲线找第一次自下向上到达指定高度的时刻，再从同一步的速度样本插值。速度来自独立的场观测量。TP2D、FreeLIFE、MooNMD 各自使用本组的时间节点和形心轨迹。[工况与物性](HYSING-LVIRA-COVARIANCE-CASE2-16.md) · [固定版本的独立数值参考](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

下表的区间是求解结果减去各参考结果所得三项差值的最小值和最大值。负的到达时间差表示提前。完整数据覆盖 0.6、0.8、1.0 和 1.1 m 四个高度。

| 形心高 (m) | 每直径格数 / 步长 | 到达时间差 (ms) | 到达时速度差 (mm/s) |
|---|---|---:|---:|
| 1.0 | 8 / 原步长 | −25.65 至 +7.23 | −25.40 至 −15.15 |
| 1.0 | 8 / 八位取整 | −23.73 至 +9.16 | −24.72 至 −14.48 |
| 1.0 | 16 / 原步长 | −44.62 至 −11.74 | −3.23 至 +7.01 |
| 1.1 | 16 / 原步长 | −71.01 至 −18.59 | +0.29 至 +10.22 |

在 1.0 m 处，加密使到达时的速度进入三组参考范围，但气泡比三组都更早到达。到 1.1 m 时，16 格结果比三组都早、也比三组都快。不同高度给出不同结论，这两个网格无法确定渐近收敛阶。

## 复现

在 TensorFVM 仓库根目录使用已归档的完整轨迹。输出记录每个输入的 SHA-256、各参考的到达时刻和速度，以及逐组有符号误差。独立执行两次后处理得到完全相同的 JSON。[数值归档](artifacts/leg_hysing/case2_lvira_height_arrival.json)

```bash
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_height_arrival.py ff-angular/src/assets/files/bubble2 \
  "$d/case2_lvira_covariance_history_8.json" "$d/case2_lvira_step_bins_history_8.json" \
  "$d/case2_lvira_covariance_history_16.json" --check-against "$d/case2_lvira_height_arrival.json"
python -m pytest -q tests/test_hysing_height_arrival.py
```
