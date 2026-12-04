# 保持同一速度场，交叉施加两份毛细面力会怎样改变气泡压力？

从三秒时的两份液相分数出发，使用同一份 SI 速度场、重力和 0.1 ms 时间步。先对两个相场分别推进，保存输运之后、压力投影之前的原生水平和垂直面力。再重复两次推进，让各自的相场接收对方的毛细面力。检查接收方在换力前重算的力与第一次完全相同。

将四次所得压力记为 Pij，其中 i 表示接收相场、j 表示面力来源。面力项取 (P01−P00 + P11−P10)/2，接收相场项取 (P10−P00 + P11−P01)/2。逐格相加应等于 P11−P00；再用既有载荷开关实验独立核对总场的去均值 RMS、峰值和梯度。

比较两项同总差的有符号协方差份额。接收相场项包含密度、输运和其余离散算子的共同变化。这个实验回答三秒端点的单步压力问题，两个占比不能直接用于整条轨迹。

| 分项 | 去均值 RMS (Pa) | 去均值峰值 (Pa) | 协方差占比 (%) |
|---|---:|---:|---:|
| 毛细面力来源 | 0.607978 | 18.2494 | 100.519 |
| 接收相场 | 0.0786562 | 1.43686 | -0.519375 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_crossed_face_loads.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_phase_pressure_loads_3s.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_face_loads.json
```

[完整回归数据](artifacts/leg_hysing/case2_crossed_face_loads.json) · [成对相场](HYSING-CURVATURE-STATE-REPLAY.md)
