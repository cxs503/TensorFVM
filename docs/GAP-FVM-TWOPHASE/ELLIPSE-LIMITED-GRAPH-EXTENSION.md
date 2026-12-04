# 用同侧三个已解析单元限制曲率外推

新增可选面曲率 `height_circular_limited_extension`。当接收单元缺少直接高度函数时，从与其共享面的已解析供体取曲率。沿同一坐标方向再向供体内部查找两个已解析且法向一致的单元。最近两个曲率差同号时取绝对值较小的差，异号或缺少支持时增量为零。按原供体权重平均修正后的曲率，不递归传递外推结果。

解析椭圆的半轴为 0.28 m 和 0.07 m，表面张力为 1.96 N/m。不同角度和四个亚格位置使用相同的面积分数、精确积分法向及端点切线参考。表中为四个位置平均的相对 L2 合力误差。

| 单方向格数 | 旋转角 | 常值供体 | 限制斜率供体 | 改善 / 持平 / 变差的工况数 |
|---:|---:|---:|---:|---:|
| 32 | 0° | 82.8553% | 82.8083% | 4 / 0 / 0 |
| 32 | 31° | 30.6454% | 30.3677% | 4 / 0 / 0 |
| 64 | 0° | 32.9796% | 32.9771% | 3 / 1 / 0 |
| 64 | 31° | 37.4158% | 34.3619% | 4 / 0 / 0 |
| 128 | 0° | 6.7160% | 6.7160% | 0 / 4 / 0 |
| 128 | 31° | 14.4709% | 13.3078% | 2 / 0 / 2 |

误差变化绝对值不超过 10⁻¹² 计为持平。不同粒度和偏移下的误差可分别上升或下降。方法保持原有默认设置；移动界面的速度、末态裙部与单位敏感性需要另行比较。

## 复算

独立标量循环复核了 24 个网格与位置的相对误差。回归检验两轴正反向索引、不一致法向、缺失供体、斜率变号和两个实际 MAC 面力方向。用以下命令重建此表的输入：

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_ellipse_capillary_resultants.py --force-budget --tangent-force --routes --limited-extension > /tmp/limited.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_limited_graph_extension.json /tmp/limited.json
python -m pytest -q tests/test_height_function_curvature.py tests/test_ellipse_capillary_resultants.py
```

[完整结果](artifacts/leg_hysing/ellipse_limited_graph_extension.json) · [邻格外推的误差占比](ELLIPSE-CURVATURE-ROUTE-ERROR.md)

[每直径 8 格的 Hysing 动态算例](HYSING-LIMITED-EXTENSION-8.md)

[每直径 16 格的 Hysing 动态算例](HYSING-LIMITED-EXTENSION-16.md)
