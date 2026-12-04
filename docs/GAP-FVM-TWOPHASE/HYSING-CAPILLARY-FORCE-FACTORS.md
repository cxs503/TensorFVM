# 三秒时的毛细面力差主要来自曲率还是相分数梯度？

载入 Hysing 工况二每直径 24 格、三秒时的两份液相分数。它们来自两条独立推进的单位换算轨迹，均已还原为 SI。保持这两份相场固定，在每个内部面计算系数 K（表面张力乘面曲率）和法向相分数梯度 G。用 K G 重建原求解器实际施加的毛细力密度，逐面核对，单位为 N/m³。

用两份梯度的平均值乘系数差，得到曲率项；用两份系数的平均值乘梯度差，得到梯度项。先核对两项之和等于原生面力差，再分别与总差做内积并除以总差的平方范数。占比之和应为 1，负占比表示该项在总体上抵消差异。水平、垂直面分别计算后，合并全部面再做一次内积。

试比较两个方向的结果。该实验只测冻结相场上的瞬时力密度；若要判断压差，还需推进压力投影。

| 面方向 | RMS (N/m³) | 曲率贡献 (%) | 梯度贡献 (%) |
|---|---:|---:|---:|
| horizontal | 44.1954 | 101.708 | -1.70826 |
| vertical | 13.6997 | 99.8527 | 0.147336 |
| combined | 32.6464 | 101.544 | -1.54402 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_capillary_force_factors.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_capillary_force_factors.json
```

[完整回归数据](artifacts/leg_hysing/case2_capillary_force_factors.json) · [成对相场](HYSING-CURVATURE-STATE-REPLAY.md)
