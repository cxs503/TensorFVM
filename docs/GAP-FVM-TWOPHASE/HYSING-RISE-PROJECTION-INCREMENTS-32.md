# 每直径 32 格时，预测速度与 RT0 投影怎样共同改变气泡上升速度？

Hysing 工况二，1 × 2 m 槽内直径 0.5 m 的静止气泡上升至 3 s。用 Youngs 输运、已解析曲率供体与 RT0 毛细力重放 11895 个接受步。逐步核对原始 SI 时钟和气相平均速度，三个外部参考文件组为 TP2D、FreeLIFE 和 MooNMD。

每个单元的气相权重取步前、步后各自归一化气相分数的算术平均。以此权重分别对预测面速度减步前面速度，以及步末投影面速度减预测面速度作气相平均。两项之和恢复速度场增量；再加权重改变引起的输运项才得到实际的整泡速度变化。下表各项均为从窗口起点开始累积的增量对该窗口的时间平均，以 mm/s 计。两个合并窗均以各自的入口重新计算。

| 时窗 (s) | 预测步骤 | RT0 投影至接受状态 | 速度场合计 | 气相权重 | 对三组参考的平均速度偏差 |
|---|---:|---:|---:|---:|---:|
| 1.5–1.75 | -1077.29155 | +1103.78310 | +26.49155 | -24.07013 | -1.31985 |
| 1.75–2 | -1494.00179 | +1518.39487 | +24.39308 | -20.48651 | -2.94878 |
| 2–2.25 | -1513.46212 | +1530.79065 | +17.32853 | -19.76859 | -3.29530 |
| 2.25–2.5 | -1165.25271 | +1175.08039 | +9.82768 | -15.49256 | +1.15499 |
| 2.5–2.75 | -942.70040 | +955.56819 | +12.86778 | -14.54926 | +2.82247 |
| 2.75–3 | -853.23494 | +869.01295 | +15.77801 | -16.01884 | +3.54725 |
| 1.5–2.25 | -3912.77913 | +3986.82098 | +74.04185 | -65.89842 | -2.52131 |
| 2.25–3 | -3096.80642 | +3132.06964 | +35.26322 | -45.19384 | +2.50824 |

预测项包含预测器实际组装的全部力和输运项；投影项计量传给投影的面速度与接受速度之差，其中包括 RT0 毛细跳跃处理。这一差分无法单独给出压力、黏性或表面张力各自的连续物理贡献。

原轨迹的时间、速度、三个参考的文件哈希、各时窗积分和运动学分解全部逐项重现。两次带记录的完整重放逐字节一致。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_window_rise_increments.py "$ref" "$d/case2_transport_youngs_history_32.json" --split-projection --check-against "$d/case2_rise_projection_increments_32.json"
python -m pytest -q tests/test_hysing_window_rise_increments.py
```

[逐窗记录与参考哈希](artifacts/leg_hysing/case2_rise_projection_increments_32.json) · [原始运动学分解](HYSING-WINDOW-RISE-INCREMENTS-32.md)
