# 从拟合抛物线的端点受力估算曲率

在局部抛物线拟合补充高度函数的单元中，新增可选面曲率方法 `height_circular_tangent_force_extension`。设拟合弧两端单位切向为 T₀、T₁，弦对应的积分法向为 N。沿用液相符号约定，取 κ = −(T₁−T₀)·N/|N|²。该系数使拟合抛物线上受单一曲率限制的向量力误差最小。真实界面与拟合抛物线之间仍有几何误差。

回归取 1 m 方域、半轴 0.28、0.07 m 的椭圆，σ=1.96 N/m。取两个角度、四个位置和三张网格；逐格用真实椭圆的端点切线差给出独立力参考。下表是四个亚网格位置平均的相对 L2 力误差。

| 格数 | 旋转角 | 弧长平均 | 拟合切线力投影 | 精确几何的单曲率下限 |
|---:|---:|---:|---:|---:|
| 32 | 0° | 82.8905% | 82.8553% | 10.5725% |
| 32 | 31° | 30.9387% | 30.6454% | 9.7879% |
| 64 | 0° | 32.9795% | 32.9796% | 3.3727% |
| 64 | 31° | 37.4196% | 37.4158% | 3.2724% |
| 128 | 0° | 6.7160% | 6.7160% | 0.9246% |
| 128 | 31° | 14.4707% | 14.4709% | 0.9733% |

在三个等距或非等距网格尺寸上，用独立的高斯点最小二乘重建抛物线，直接对端点单位切线做差。分别检查两个 MAC 面方向实际收到的力。完整椭圆结果经两次独立运行复现。本案例测量静态几何给出的力，Hysing 气泡运动另用从静止起步的时间积分验证。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_ellipse_capillary_resultants.py --force-budget --tangent-force > /tmp/tangent-force.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_tangent_force_curvature.json /tmp/tangent-force.json
python -m pytest -q tests/test_height_function_curvature.py tests/test_ellipse_capillary_resultants.py
```

[各工况的曲率和力误差](artifacts/leg_hysing/ellipse_tangent_force_curvature.json) · [常数曲率的误差下限](ELLIPSE-CURVATURE-FORCE-FLOOR.md)

[检查三类单元的力误差](ELLIPSE-CURVATURE-ROUTE-ERROR.md)

[每直径 8 格的 Hysing 动态算例](HYSING-TANGENT-FORCE-8.md)

[每直径 16 格的 Hysing 动态算例](HYSING-TANGENT-FORCE-16.md)
