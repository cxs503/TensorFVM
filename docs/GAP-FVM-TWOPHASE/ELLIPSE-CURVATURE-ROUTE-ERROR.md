# 椭圆上的毛细合力误差来自哪些曲率单元？

在边长 1 m 的方域中取半轴 0.28 m 和 0.07 m 的椭圆，张力 1.96 N/m。分别使用单方向 32、64、128 格，两种角度及四个亚格偏移。按每格实际返回的曲率分成三组：直接由高度函数给出、由相邻高度函数外推，以及前两者均未覆盖的单元。第三组包括局部抛物线与底层备用估计。

每格的独立参考为 σ(T₁−T₀)。离散力使用精确几何积分法向和求解器曲率。在每个位置分别对误差向量模的平方求和，计算三组占比。下表列出**切线力投影**方法在四个偏移上的平均占比。

| 单方向格数 | 角度 | 直接高度函数 | 邻格外推 | 其余单元 |
|---:|---:|---:|---:|---:|
| 32 | 0° | 1.671% | 48.470% | 49.859% |
| 32 | 31° | 0.147% | 29.059% | 70.793% |
| 64 | 0° | 12.429% | 86.538% | 1.033% |
| 64 | 31° | 1.212% | 96.757% | 2.031% |
| 128 | 0° | 85.551% | 14.449% | 0.000% |
| 128 | 31° | 7.699% | 85.592% | 6.709% |

全场平方误差等于三组贡献之和。占比还受各组单元数与该区域真实受力大小影响，实际选择下一项改动时应同时检查绝对误差。

## 复算

合成单元测试覆盖三类非重叠掩码、零参考力和重复归类。复算所得的全部旧观测量必须与上一个未分组的 benchmark 相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_ellipse_capillary_resultants.py --force-budget --tangent-force --routes > /tmp/routes.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_curvature_routes.json /tmp/routes.json
python -m pytest -q tests/test_ellipse_capillary_resultants.py
```

[24 组完整数据](artifacts/leg_hysing/ellipse_curvature_routes.json) · [切线力投影的构造](ELLIPSE-TANGENT-FORCE-CURVATURE.md)

[用同侧供体限制曲率外推](ELLIPSE-LIMITED-GRAPH-EXTENSION.md)
