# 局部坐标系怎样影响细长椭圆的曲率估计？

选用偏心圆、轴比 2 和 4 的椭圆，在 32、64 和 128 格正方形网格上比较两种曲率重构。两者都从完整的高度函数传递曲率。对剩余单元，原方案以最近的界面面片为局部坐标系；新增的 height_circular_weighted_frame_extension 以面片长度与距接收点的距离加权，确定拟合抛物线的中心和法向，并在附近法向不一致时降低拟合权重。

解析参考取每个单元内椭圆弧两端的切线转角。用计算的有符号曲率乘以弧长，与对应解析转角逐格比较，取绝对误差之和并除以 2π。复算时一并检查椭圆面积、总转角和接收到传递曲率的单元数。

先看轴比 4、旋转 31° 的三行：这一改动在 32 格和 128 格时减小误差，在 64 格时增大误差。再比较轴比 2 的结果，判断加密和旋转是否改变了排序。完整气泡轨迹需要单独验证。

| 网格边长（格） | 长短轴比 | 旋转角（°） | 最近面片坐标系误差 (%) | 加权坐标系误差 (%) |
|---:|---:|---:|---:|---:|
| 32 | 1 | 0 | 0.0000 | 0.0000 |
| 32 | 2 | 0 | 4.6104 | 4.6104 |
| 32 | 2 | 31 | 6.8960 | 6.8091 |
| 32 | 4 | 0 | 60.0551 | 54.8849 |
| 32 | 4 | 31 | 20.4607 | 17.7190 |
| 64 | 1 | 0 | 0.0000 | 0.0000 |
| 64 | 2 | 0 | 1.8446 | 1.8446 |
| 64 | 2 | 31 | 1.2623 | 1.2623 |
| 64 | 4 | 0 | 32.7400 | 32.7400 |
| 64 | 4 | 31 | 24.2266 | 24.5355 |
| 128 | 1 | 0 | 0.0000 | 0.0000 |
| 128 | 2 | 0 | 0.6416 | 0.6416 |
| 128 | 2 | 31 | 0.3869 | 0.3869 |
| 128 | 4 | 0 | 5.4259 | 5.4259 |
| 128 | 4 | 31 | 6.5366 | 6.4460 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_height_function_curvature.py tests/test_two_phase_curvature.py
python scripts/verify_hysing_ellipse_arc_extension.py --resolved-donors --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_resolved_arc_donors.json
python scripts/verify_hysing_ellipse_arc_extension.py --resolved-donors --weighted-frame --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_resolved_weighted_frame.json
```

[逐工况解析误差](artifacts/leg_hysing/ellipse_resolved_weighted_frame.json) · [原方案](artifacts/leg_hysing/ellipse_resolved_arc_donors.json)
