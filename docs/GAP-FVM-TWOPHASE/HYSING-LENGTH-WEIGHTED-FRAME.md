# 曲率供体的权重与局部拟合坐标系怎样共同影响界面误差？

比较两项独立选择。第一项决定怎样合并已解析高度函数的曲率，分别以混合相分数或界面面片长度加权。第二项决定在缺少可用供体时，采用最近面片还是多个邻近面片确定抛物线拟合坐标系。新的 height_circular_length_weighted_frame_extension 同时使用面片长度供体和加权坐标系。

在 32、64、128 格网格上生成偏心圆与轴比 2、4 的椭圆。用每一格弧长乘估计曲率，和该格弧段两端解析切线转角比较；将绝对误差之和除以 2π。表内单位为百分比。固定其中一项再比较另一项，并检查较粗网格上的排序能否延续到较细网格。完整气泡工况还须独立检查速度、裙部和压力。

| 网格边长（格） | 轴比 | 旋转角（°） | 相分数＋最近面片 | 长度＋最近面片 | 相分数＋加权坐标系 | 长度＋加权坐标系 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 32 | 2 | 0 | 4.61042 | 4.89855 | 4.61042 | 4.89855 |
| 32 | 2 | 31 | 6.89601 | 6.76535 | 6.80912 | 6.67846 |
| 32 | 4 | 0 | 60.05513 | 60.05513 | 54.88493 | 54.88493 |
| 32 | 4 | 31 | 20.46071 | 20.39268 | 17.71900 | 17.65097 |
| 64 | 1 | 0 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 64 | 2 | 0 | 1.84460 | 1.84466 | 1.84460 | 1.84466 |
| 64 | 2 | 31 | 1.26234 | 1.15977 | 1.26234 | 1.15977 |
| 64 | 4 | 0 | 32.74000 | 29.70105 | 32.74000 | 29.70105 |
| 64 | 4 | 31 | 24.22661 | 24.22646 | 24.53550 | 24.53534 |
| 128 | 1 | 0 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 128 | 2 | 0 | 0.64157 | 0.64157 | 0.64157 | 0.64157 |
| 128 | 2 | 31 | 0.38687 | 0.38689 | 0.38687 | 0.38689 |
| 128 | 4 | 0 | 5.42593 | 5.51308 | 5.42593 | 5.51308 |
| 128 | 4 | 31 | 6.53655 | 5.98482 | 6.44598 | 5.89425 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py tests/test_two_phase_curvature.py
python scripts/verify_hysing_ellipse_arc_extension.py --resolved-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_resolved_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_length_weighted_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --resolved-donors --weighted-frame --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_resolved_weighted_frame.json
python scripts/verify_hysing_ellipse_arc_extension.py --length-weighted-donors --weighted-frame --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_length_weighted_frame.json
```

[组合算子的 15 组回归结果](artifacts/leg_hysing/ellipse_length_weighted_frame.json)
