# 保持相同起点、物理时间步和扫掠顺序后，两套单位的一步差异有多大？

在每直径 8 格的完整 Hysing 工况二水槽内，两种通量更新分别使用 SI 单位从静止连续推进到 3 s。在每个 0.25 s 窗口开始后的第一个接受步，复制该步起点的相场、面速度和压力，并保留下一次分裂扫掠的方向。两份复制分别用 SI 和长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的单位表示。

用相同的物理时间步推进两份复制，逐单元确认原生 SI 复制与连续轨迹的下一步完全一致。把另一份结果还原到 SI 后，对照相分数、速度以及去均值后的压力。准确的单位换算应给出零差值。

下表给出 12 个采样步的最大单步差，同时列出 3 s 时少数相分数在 (0,10⁻¹²] 内的单元数。与上一节完全独立推进到 3 s 的单位偏差对照，可区分局部误差与历史累积；采样未覆盖其余接受步的峰值。

| 通量更新 | 末态微量相单元数 | 单步最大相分数差 | 单步最大速度差 (m/s) | 单步最大去均值压差 (Pa) |
|---|---:|---:|---:|---:|
| 原更新 | 404 | 2.22045e-16 | 3.2474e-14 | 3.16358e-11 |
| 互补通量 | 20 | 1.11022e-16 | 1.83742e-14 | 3.41671e-11 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_complementary_common_step.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_complementary_common_step.json
```

[十二个共同物理时间步的回归](artifacts/leg_hysing/hysing_complementary_common_step.json) · [独立推进的单位对照](HYSING-COMPLEMENTARY-SPLIT-8.md)
