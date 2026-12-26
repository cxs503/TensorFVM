# 从切线方向计算椭圆界面的分格表面张力

在 1 m 方域内取半轴 0.28 m、0.07 m 的椭圆，界面张力 σ = 1.96 N/m，与 Hysing 工况二相同。分别旋转 0°、31°，在每个坐标方向用 0.125 或 0.625 格的亚网格偏移。对每个单元内沿逆时针方向的弧段，设起点和终点的单位切线为 T₀ 和 T₁。每单位出平面深度的精确毛细合力是 σ(T₁−T₀)，单位 N/m。闭合界面的总力为零。

离散曲率取自投影平均或弧长平均的高度函数重构，面积分数由解析椭圆生成。两组均使用相同的精确外法向积分 (Δy,−Δx)。逐格把有符号曲率乘以该积分和 σ，再与解析合力比较。这样可以单独测量曲率误差对合力的影响。完整 RT0 压力与速度推进还包含面力投影和压力求解。

| 单方向格数 | 角度 | 投影平均相对误差 | 弧长平均相对误差 | 投影平均闭合残力 (N/m) | 弧长平均闭合残力 (N/m) |
|---:|---:|---:|---:|---:|---:|
| 32 | 0° | 60.971% | 61.059% | 4.43214 | 4.47058 |
| 32 | 31° | 25.382% | 25.882% | 0.70264 | 0.68679 |
| 64 | 0° | 20.877% | 20.877% | 1.26575 | 1.26575 |
| 64 | 31° | 20.205% | 20.209% | 0.76040 | 0.76148 |
| 128 | 0° | 5.215% | 5.215% | 0.07626 | 0.07626 |
| 128 | 31° | 5.906% | 5.906% | 0.36375 | 0.36375 |

相对误差为逐格误差向量的模之和除以逐格参考力的模之和，表中对四个位置取算术平均。闭合残力取四个位置中最大的净力模。方向相反的局部误差可以相消，因此两个指标应分别计算。

## 独立回归和复算

解析圆的每格结果满足 F/σ = −∫n ds /r。与坐标轴对齐的椭圆，右上四分之一弧的切线从 (0,1) 转为 (−1,0)，对应 F/σ = (−1,−1)。回归覆盖圆、旋转坐标和四分之一弧。两次计算的全部 24 组输出逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_ellipse_capillary_resultants.py > /tmp/ellipse-forces.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_capillary_resultants.json /tmp/ellipse-forces.json
python -m pytest -q tests/test_ellipse_capillary_resultants.py
```

[逐格方法的 24 组误差记录](artifacts/leg_hysing/ellipse_capillary_resultants.json) · [两种平均曲率的定义](ELLIPSE-ARC-MEAN-CURVATURE.md)

[把合力误差分解为曲率取值和方向误差](ELLIPSE-CURVATURE-FORCE-FLOOR.md)
