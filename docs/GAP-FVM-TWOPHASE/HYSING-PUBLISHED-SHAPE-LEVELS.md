# Hysing 工况二的末态轮廓随参考级别变化多少？

沿用每直径 48 格的 Youngs 整槽计算及其 3 s 液相体积分数。工况二气泡直径 0.5 m，水槽 1 × 2 m，液气密度 1000/1 kg/m³、动力黏度 10/0.1 Pa·s、重力 0.98 m/s²、表面张力 1.96 N/m。本案例只更换对照轮廓。使用公开的 TP2D 五级、FreeLIFE 三级和 MooNMD 一级，共九份末态线段文件。

拼接端点构建闭合分量。分别求两级多边形及其并集的面积，用两倍并集减两级面积得到对称差。将求解器重构的气相多边形与各级参考直接求交，分别统计整泡和 y<0.8125 m 的裙部。比较时保留脱落分量。下表面积差单位为 cm²。

| 外部解 | 最后两级 | 轮廓分量数 | 参考间整泡差 | 求解器对最细级整泡差 | 参考间裙部差 | 求解器对最细级裙部差 |
|---|---|---|---:|---:|---:|---:|
| TP2D | 7 → 8 | 6 → 6 | 40.538 | 106.440 | 24.905 | 23.395 |
| FreeLIFE | 2 → 3 | 7 → 4 | 152.275 | 155.332 | 70.787 | 53.026 |
| MooNMD | 仅 4 | 1 | — | 138.380 | — | 23.373 |

两组有多级轮廓的参考均显示，求解器对最细级的裙部差小于参考自身最后一次细化的变化。整泡的比较则分别超过 40.538 和 152.275 cm²。两级差反映这两个已发布几何之间的距离，无法据此判定求解器的真实误差。TP2D 的裙部差从 6 → 7 级的 10.785 增为 7 → 8 级的 24.905 cm²，尚未表现出逐级单调减小。

[逐级面积、分量数和文件摘要](artifacts/leg_hysing/published_shape_levels.json) · [速度、高度和圆度的对应级别](HYSING-PUBLISHED-REFINEMENT.md) · [公开轮廓](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2/shape)

## 复算

两次复算输出逐字节一致。程序重新核对求解器对三组最细轮廓的既有记录，并对相邻级别验证面积距离的三角不等式。独立以 GEOS 对六对相邻参考轮廓做布尔对称差和裙部裁剪，12 项面积与表内积分的最大差为 5.5×10⁻¹² cm²。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_external_shape_levels.py ff-angular/src/assets/files/bubble2/shape "$d/case2_transport_youngs_history_48.json" > /tmp/shape-levels.json
diff -u "$d/published_shape_levels.json" /tmp/shape-levels.json
python -m pytest -q tests/test_hysing_polygon_consensus.py
```
