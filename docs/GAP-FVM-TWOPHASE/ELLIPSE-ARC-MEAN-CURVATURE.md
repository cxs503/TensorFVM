# 沿拟合界面弧长平均曲率

新增可选面曲率方法 `height_circular_arc_average_extension`。在需要用局部抛物线补充曲率的网格单元中，沿接收线段在拟合抛物线上对应的弧段求平均。抛物线、投影端点和邻域拟合权重与投影平均方法相同。

设切向坐标为 t，斜率为 p=z′(t)，弧长元为 √(1+p²) dt。按此处法向约定，有符号曲率的弧长积分等于负的切线转角。两端切线方向差除以拟合弧长给出平均曲率。实现用两端斜率的叉积与点积求转角，并在双曲坐标中计算平均弧长元，使相邻斜率趋同时仍能取到局部曲率。网格坐标经长度归一化后，输出恢复为 m⁻¹。

在 1 m 方域内取半轴 0.28、0.07 m 的解析椭圆，水平或旋转 31°。每轴平移 0.125 或 0.625 格，共四个网格内位置。用椭圆和单元边界的交点求精确切线转角，比较离散曲率乘以真实弧长的误差。表中为两种方法给出不同曲率的弧段，误差取绝对值后在四个位置上求和。

| 单方向格数 | 旋转角 | 改变的弧段数 | 投影平均误差 (rad) | 弧长平均误差 (rad) |
|---:|---:|---:|---:|---:|
| 32 | 0° | 36 | 4.579574 | 4.607433 |
| 32 | 31° | 25 | 3.258684 | 3.416935 |
| 64 | 0° | 4 | 0.160171 | 0.160128 |
| 64 | 31° | 8 | 0.321108 | 0.321559 |
| 128 | 0° | 0 | 0 | 0 |
| 128 | 31° | 5 | 0.065828 | 0.065762 |

粗网格上，两种朝向的弧长平均误差均较大。128 格水平椭圆没有发生曲率变化的弧段，表中两个零只针对该子集。逐位置 JSON 同时保留整条椭圆的相对 L1 转角误差。这项静态检验只度量曲率，Hysing 气泡的速度和裙部需在动态工况分别验收。

两次复算的 JSON 逐字节一致。63 项曲率回归通过，包括独立高斯积分、方格和矩形格拟合，以及两个交错网格面方向的力。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_facet_midpoint_offsets.py --arc-average --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/arc_average_ellipse.json
python -m pytest -q tests/test_height_function_curvature.py
```

[逐位置误差与有效弧长](artifacts/leg_hysing/arc_average_ellipse.json)

[每直径 8 格的 Hysing 动态算例](HYSING-ARC-MEAN-CURVATURE-8.md)

[用切线差核对每格表面张力](ELLIPSE-CAPILLARY-RESULTANTS.md)

[每直径 16 格的 Hysing 动态算例](HYSING-ARC-MEAN-CURVATURE-16.md)
