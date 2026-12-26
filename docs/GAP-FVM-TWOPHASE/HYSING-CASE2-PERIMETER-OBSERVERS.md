# 换一种周长测量方法，三组气泡末态轮廓的圆度偏差会缩小吗？

对 TP2D、FreeLIFE 和 MooNMD 各自的三秒末态轮廓，累加全部多边形边长和面积，直接计算圆度 2√(πA)/P。对每初始直径 16、24、32、48、64 格的网格分别积分体积分数。根据原始边是否穿过单元，将边界之外应为纯相的单元恢复为零或一，并核对气相面积。

在同一体积分数字段上比较生产版圆度、只累加单元内 PLIC 切面长度得到的圆度，以及将相邻单元不匹配的气相面段也计入周长后得到的圆度。后者对应重构气相并集的实际内部边界。对三种法向分别检查，表中取 32 格 ELVIRA，列出观测值减原始多边形值的带符号偏差。

网格总面积一致时，周长偏大将使圆度偏小。用归档中的切面长度与接缝长度重算圆度，再跨三个独立轮廓比较。这一试验保持末态形状固定，量化观测算法本身的影响。

| 32 格参考组 | 原始圆度 | 生产版偏差 | 切面偏差 | 含接缝偏差 |
|---|---:|---:|---:|---:|
| TP2D | 0.714621 | +0.140770 | +0.000188 | -0.052025 |
| FreeLIFE | 0.464398 | +0.339719 | +0.067352 | -0.035761 |
| MooNMD | 0.514316 | +0.336438 | +0.063079 | -0.069990 |

## 对齐 3 秒的发表值

数表与轮廓应在同一物理时刻比较。TP2D 在 3 s 有一行，圆度为 0.714621；FreeLIFE 的同刻圆度为 0.46470793。MooNMD 的相邻两行为 (2.999439 s, 0.5144436) 与 (3.004490 s, 0.5137801)。线性插值得 0.514369907。用这一数值减去或比较观测值时，要先确定误差的符号约定。

早期归档取了数表的末行，MooNMD 末行对应 4.039896 s、圆度 0.4436783，使“模拟减发表值”的误差偏大 0.070691607。TP2D 末行在 3.0002 s，对应偏差为 −0.000020。重算覆盖三组参考的五种网格和六个耦合末态场。用上面两个 MooNMD 采样点手算插值，再与归档中的发表值核对。

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_case2_perimeter_observers.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_case2_perimeter_observers.json
```

[三组轮廓的观测误差](artifacts/leg_hysing/hysing_case2_perimeter_observers.json) · [六条耦合轨迹的圆度误差分解](HYSING-TRANSPORT-CIRCULARITY-BIAS.md)
