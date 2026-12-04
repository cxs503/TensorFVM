# 从静止到 3 s 都按 SI 的物理时间步推进，单位偏差会消失吗？

在每直径 8 格的 Hysing 工况二，针对原更新和互补通量各推进三条完整轨迹。第一条用 SI 自适应时间步，第二条用换算单位并逐步重放第一条轨迹的物理时间步，第三条用同样的换算单位独立选择时间步。三个求解器均从静止启动。

将每一步的 SI 时间增量除以时间单位再交给第二条轨迹，保留其自身相场、速度、压力和扫掠次序。核对每步物理时刻、总步数及独立自适应终点相对已归档结果的误差。另记录重放步长与该轨迹当步稳定步长之比的最大值。

表中比较两种时钟下末态的原始最大压差，回归同时列出压力均值、去均值差和面速度差。互补通量重放的最大步长比为 1.001817，说明原生步长最多超过换算轨迹自身的稳定步长估计约 0.182%。重放试验可用于衡量轨迹对步长的敏感程度，单凭该结果无法确定压力偏差的具体来源。

| 更新 | SI 步数 | 独立换算步数 | 重放时钟最大偏差 (s) | 重放步长 / 当步稳定估计（最大） | 重放末态最大压差 (Pa) | 独立末态最大压差 (Pa) |
|---|---:|---:|---:|---:|---:|---:|
| 原更新 | 767 | 767 | 3.9968e-15 | 1.000000013 | 6.44161e-07 | 2.0796e-06 |
| 互补通量 | 767 | 767 | 4.88498e-15 | 1.001816530 | 1.80173 | 0.048691 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_complementary_matched_clock.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_factor_controls.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_split_8_units.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_complementary_matched_clock.json
```

[重放原生时间步序列的全程单位误差](artifacts/leg_hysing/hysing_complementary_matched_clock.json) · [固定同一起点的单步对照](HYSING-COMPLEMENTARY-COMMON-STEP.md)
