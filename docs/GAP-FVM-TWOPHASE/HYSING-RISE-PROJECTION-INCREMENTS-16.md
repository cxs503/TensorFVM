# 每直径 16 格时，预测速度与 RT0 投影怎样共同改变气泡上升速度？

Hysing 工况二，1 × 2 m 槽内直径 0.5 m 的静止气泡上升至 3 s。用 Youngs 输运、已解析曲率供体与 RT0 毛细力重放 3005 个接受步。逐步核对原始 SI 时钟和气相平均速度，三个外部参考文件组为 TP2D、FreeLIFE 和 MooNMD。

每个单元的气相权重取步前、步后各自归一化气相分数的算术平均。以此权重分别对预测面速度减步前面速度，以及步末投影面速度减预测面速度作气相平均。两项之和恢复速度场增量；再加权重改变引起的输运项才得到实际的整泡速度变化。下表各项均为从窗口起点开始累积的增量对该窗口的时间平均，以 mm/s 计。两个合并窗均以各自的入口重新计算。

| 时窗 (s) | 预测步骤 | RT0 投影至接受状态 | 速度场合计 | 气相权重 | 对三组参考的平均速度偏差 |
|---|---:|---:|---:|---:|---:|
| 1.5–1.75 | -941.11365 | +970.63775 | +29.52411 | -28.16315 | +2.80917 |
| 1.75–2 | -1071.27265 | +1096.72840 | +25.45575 | -27.30803 | -5.27795 |
| 2–2.25 | -804.60486 | +832.43876 | +27.83390 | -25.93838 | -6.56991 |
| 2.25–2.5 | -801.24362 | +815.84403 | +14.60041 | -20.30508 | +1.18641 |
| 2.5–2.75 | -672.55937 | +688.31375 | +15.75438 | -17.84321 | +2.16598 |
| 2.75–3 | -600.45523 | +618.89092 | +18.43570 | -19.09524 | +2.92977 |
| 1.5–2.25 | -2938.89478 | +3024.09527 | +85.20049 | -82.73814 | -3.01290 |
| 2.25–3 | -2168.72594 | +2214.36201 | +45.63607 | -56.05208 | +2.09405 |

预测项包含预测器实际组装的全部力和输运项；投影项计量传给投影的面速度与接受速度之差，其中包括 RT0 毛细跳跃处理。这一差分无法单独给出压力、黏性或表面张力各自的连续物理贡献。

原轨迹的时间、速度、三个参考的文件哈希、各时窗积分和运动学分解全部逐项重现。两次带记录的完整重放逐字节一致。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_window_rise_increments.py "$ref" "$d/rt0_capillary_resolved_face_history_16.json" --split-projection --check-against "$d/case2_rise_projection_increments_16.json"
python -m pytest -q tests/test_hysing_window_rise_increments.py
```

[逐窗记录与参考哈希](artifacts/leg_hysing/case2_rise_projection_increments_16.json) · [原始运动学分解](HYSING-WINDOW-RISE-INCREMENTS-16.md)
