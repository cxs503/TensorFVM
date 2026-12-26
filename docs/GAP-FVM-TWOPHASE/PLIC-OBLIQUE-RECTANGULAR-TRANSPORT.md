# 矩形网格推进斜界面一步后，液相分数与精确平移相差多少？

在 24×20 网格上用半平面定义液体，法向角取 ±27°、±63°。设物理时间步 0.02 s，水平和竖向 Courant 数取 (0.37,−0.23) 或其相反数。测试长宽比 3、1/3 和 1，两种扫掠顺序分别调用 advect_plic 完成同一次平移。

精确参考直接积分平移后的原始半平面。在单位单元中反射负系数方向后，液相满足 aξ+bη≤s。单位方格内的面积是 [s₊²−(s−a)₊²−(s−b)₊²+(s−a−b)₊²]/(2ab)，其中 z₊=max(z,0)。初态和终态都用此公式生成。统计时舍弃外围四圈，避免边界填充干扰内部计算。

比较 Youngs、ELVIRA、LVIRA 的单元最大分数误差及面积绝对误差之和。每个网格比例的表值为 16 个方向、速度符号和扫掠顺序组合中的最大值。斜直线具有精确平面表示，弯曲界面和破碎气泡还需要其他基准。

| Δx/Δy | 方法 | 最差单元分数误差 | 最大面积绝对误差和 (cm²) |
|---:|---|---:|---:|
| 0.3333 | youngs | 0.00557844 | 0.153338 |
| 0.3333 | elvira | 1.27676e-15 | 3.58619e-14 |
| 0.3333 | lvira | 1.44329e-15 | 3.71396e-14 |
| 1 | youngs | 0.00491489 | 0.255925 |
| 1 | elvira | 1.249e-15 | 4.18283e-14 |
| 1 | lvira | 1.22125e-15 | 4.04635e-14 |
| 3 | youngs | 0.00524603 | 0.159198 |
| 3 | elvira | 1.88738e-15 | 2.87895e-14 |
| 3 | lvira | 1.77636e-15 | 2.8498e-14 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_oblique_rectangular_transport.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_oblique_rectangular_transport.json
```

[48 个工况的动态几何输运误差](artifacts/leg_hysing/plic_oblique_rectangular_transport.json) · [静态切面坐标和面占比核验](PLIC-RECTANGULAR-CELL-COORDINATES.md)
