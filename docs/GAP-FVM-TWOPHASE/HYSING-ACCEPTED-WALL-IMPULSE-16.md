# 用每个接受时间步核对气泡槽壁的冲量差

Hysing 工况二，每直径 16 格，互补分裂通量、已解析供体曲率和 RT0 毛细力。SI 计算及以 0.5 m、0.7 m/s、1000 kg/m³ 为参考量的换算单位计算分别从静止推进至 3 s。全程分别接受 3005 与 3005 步。用上下壁的线性外推压力积分流体对壁面的竖向合力，再把单位统一为 N/m。目标为从 0.025 到 3 s 的 SI 减换算单位壁面冲量，单位 N·s/m。

```text
SI 每步合力     ─┐
                  ├─ 合并两组物理时间节点 → 各自插值 → 力差随时间积分
换算后每步合力 ─┘
```

| 算法 | 竖向冲量差 (N·s/m) |
|---|---:|
| 固定 0.0125 s 观测并积分 | +2.70047083917e-08 |
| 合并区间内的 5942 个力节点 | +1.53045001428e-08 |
| 在各自的原生节点分别积分再相减 | +1.53044652507e-08 |

在全部 240 个共同观测时刻，分别插值合力与先插值压力场再积分所得合力差，最大不一致为 8.8818e-13 N/m。固定采样积分相比所有接受步积分相差 +1.1700208e-08 N·s/m。这里的所有节点积分针对步间线性重建；求解时间离散和壁面压力外推仍会影响物理载荷精度。

## 复算练习

先用二次压力的解析算例核对时间积分，再读取两条气泡合力轨迹。分别积分前减去相同常数，有助于保留两个大数之间的小差。解释为什么在每个固定观测点重现合力，积分结果仍然会改变。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_wall_impulse_clock.py --cells 16 "$d/case2_complementary_dense_pressure_history_16.json" > /tmp/impulse.json
diff -u "$d/case2_accepted_wall_impulse_16.json" /tmp/impulse.json
python -m pytest -q tests/test_hysing_wall_impulse_clock.py
```

[接受时间步与竖向压力合力](artifacts/leg_hysing/case2_accepted_wall_impulse_16.json) · [独立解析控制](TANK-WALL-IMPULSE-CLOCK.md) · [240 次观测](HYSING-DENSE-PRESSURE-SAMPLING-16.md)
