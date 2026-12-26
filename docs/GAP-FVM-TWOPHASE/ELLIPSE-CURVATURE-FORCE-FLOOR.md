# 一个单元只给一个曲率时，能把界面力算多准？

在 1 m 方域内放置半轴为 0.28、0.07 m 的椭圆，取 Hysing 工况二的表面张力 1.96 N/m。对照 32、64、128 格，两种角度和四个亚网格位置。每格由解析弧端点的单位切线差求真实合力 F，再用准确的积分外法向 N = (Δy,−Δx) 研究常数曲率表示 σ κ N。

将 F 正交投影到 N 的方向，得到所有实数曲率可产生的最近合力 P。N 为零时取 P 为零。真实力与 P 的距离给出该单元内采用常数曲率的误差下限。计算力与 P 的距离度量所选曲率值的误差。两者的平方在全域求和后，恰好等于总误差平方和。

| 格数 | 角度 | 最低相对 L2 误差 | 投影平均的实际误差 | 弧长平均的实际误差 | 弧长平均中曲率取值占平方误差 |
|---:|---:|---:|---:|---:|---:|
| 32 | 0° | 10.572% | 82.834% | 82.890% | 93.584% |
| 32 | 31° | 9.788% | 30.007% | 30.939% | 86.658% |
| 64 | 0° | 3.373% | 32.980% | 32.979% | 98.855% |
| 64 | 31° | 3.272% | 37.416% | 37.420% | 98.953% |
| 128 | 0° | 0.925% | 6.716% | 6.716% | 98.019% |
| 128 | 31° | 0.973% | 14.471% | 14.471% | 99.424% |

每组相对 L2 误差以参考力的平方和开方为分母。先分别计算各偏移的误差与占比，再对四个偏移取平均。该下限假设法向积分精确；动态求解中的界面输运、法向重构和压力误差需要各自检验。

## 复算

将两次完整计算逐字节比较，并逐项核对未分解的力与上一案例一致。合成回归额外覆盖法向积分为零而参考合力非零的单元。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_ellipse_capillary_resultants.py --force-budget > /tmp/ellipse-floor.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/ellipse_curvature_force_floor.json /tmp/ellipse-floor.json
python -m pytest -q tests/test_ellipse_capillary_resultants.py
```

[24 组完整结果](artifacts/leg_hysing/ellipse_curvature_force_floor.json) · [端点切线给出的独立参考](ELLIPSE-CAPILLARY-RESULTANTS.md)

[用拟合抛物线的切线差计算曲率](ELLIPSE-TANGENT-FORCE-CURVATURE.md)
