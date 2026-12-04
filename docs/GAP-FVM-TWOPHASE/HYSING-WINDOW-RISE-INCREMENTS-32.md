# Hysing 工况二每直径 32 格的速度偏差是在本时间窗内产生的吗？

在 1 × 2 m 槽内，直径 0.5 m 的气泡从 (0.5, 0.5) m 静止上升。液气密度为 1000/1 kg/m³，动力黏度为 10/0.1 Pa·s，重力为 0.98 m/s²，表面张力为 1.96 N/m。采用每直径 32 格、Youngs 输运、RT0 毛细力模型与 height_circular_resolved_extension 曲率。计算从静止开始，逐步重现既有轨迹的全部 11895 个接受步的时刻和气泡平均速度。

每格气相面积份额为 w，两个竖直面速度的平均为 v，整泡速度 U=Σwv。每一步有 ΔU=Σ[(w前+w后)/2]Δv+Σ[(v前+v后)/2]Δw。这两项分别计量速度场的变化和气相在格子之间重新分布的影响。把它们逐步累加，在参考的物理时窗边界按线性插值截取，再对相对入口的累积变化取时间平均。

以下各项均为 mm/s。全窗平均偏差等于入口偏差加速度场项、加气相权重项、减参考平均增量。表中参考取三组均值。末两行各合并三个时间窗，并重新计算入口。

| 时窗 (s) | 入口偏差 | 平均速度场增量 | 平均权重增量 | 参考平均增量 | 全窗平均偏差 |
|---|---:|---:|---:|---:|---:|
| 1.5–1.75 | -0.7744 | +26.4915 | -24.0701 | +2.9669 | -1.3199 |
| 1.75–2 | -1.2152 | +24.3931 | -20.4865 | +5.6402 | -2.9488 |
| 2–2.25 | -5.1725 | +17.3285 | -19.7686 | -4.3173 | -3.2953 |
| 2.25–2.5 | +0.0136 | +9.8277 | -15.4926 | -6.8063 | +1.1550 |
| 2.5–2.75 | +2.2978 | +12.8678 | -14.5493 | -2.2062 | +2.8225 |
| 2.75–3 | +3.0196 | +15.7780 | -16.0188 | -0.7685 | +3.5473 |
| 1.5–2.25 | -0.7744 | +74.0419 | -65.8984 | +9.8904 | -2.5213 |
| 2.25–3 | +0.0136 | +35.2632 | -45.1938 | -12.4253 | +2.5082 |

在六个连续的 0.25 s 窗口中，相对入口偏差向负方向变化最多的是 1.75–2 s，平均偏差减入口偏差为 -1.7336 mm/s。逐组对照和端点净增量见 JSON。这是气相加权速度的运动学分解，压力、黏性和表面张力的单独作用还需算子级验证。

两次从静止初态重放输出逐字节相同。时刻与归档逐步对齐，速度按 5×10⁻¹⁴ m/s 绝对容差核对，端点和窗口均值分解的闭合绝对容差为 10⁻¹² m/s。

[计算与逐组对照结果](artifacts/leg_hysing/case2_window_rise_increments_32.json) · [重放轨迹](artifacts/leg_hysing/case2_transport_youngs_history_32.json)

[独立参考文件](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

### 复算命令

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_window_rise_increments.py ff-angular/src/assets/files/bubble2 "$d/case2_transport_youngs_history_32.json" --check-against "$d/case2_window_rise_increments_32.json"
python -m pytest -q tests/test_hysing_window_rise_increments.py tests/test_hysing_rise_speed_budget.py
```

[将速度场增量分到预测与投影步骤](HYSING-RISE-PROJECTION-INCREMENTS-32.md)
