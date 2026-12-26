# 少量残余气相会怎样影响 3 s 末态的 PLIC 圆度测量？

读取 Hysing 工况二的六个完整末态场，分别使用 Youngs、ELVIRA 和 LVIRA 法向重构界面。用切面与相邻面段接缝的总长度计算圆度，与同一观测方法处理的三组独立末态轮廓比较。归档分别给出模拟减同网格参考、参考自身观测偏差以及原始多边形与发表值之差。

再使用同一 ELVIRA 观测算子，将相分数不超过指定阈值的微量相在测量副本中置零，并对原始轮廓积分场使用同一阈值。这个对照不改变已归档轨迹。阈值从 0 扫描到 0.0001，同时记录改变单元数、面积变化绝对值之和与由此得到的圆度。

下表取每直径 32 格的 LVIRA 输运场，ELVIRA 只用于测量。检查面积变化相近时，圆度是否也相近，再看零阈值和 10⁻¹² 的场内切面与单元接缝分别占多少长度。

| 相分数阈值 | 改变单元数 | 改变面积绝对值和 (cm²) | 圆度 | 与同处理 TP2D 的圆度差 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.007208 | -0.655388 |
| 1e-14 | 5637 | 5.76694e-11 | 0.026762 | -0.635833 |
| 1e-12 | 7497 | 1.27764e-10 | 0.698158 | +0.035562 |
| 1e-08 | 7497 | 1.27764e-10 | 0.698158 | +0.035562 |
| 0.0001 | 7503 | 0.000375765 | 0.698259 | +0.035381 |

## 对齐 3 秒的发表值

数表与轮廓应在同一物理时刻比较。TP2D 在 3 s 有一行，圆度为 0.714621；FreeLIFE 的同刻圆度为 0.46470793。MooNMD 的相邻两行为 (2.999439 s, 0.5144436) 与 (3.004490 s, 0.5137801)。线性插值得 0.514369907。用这一数值减去或比较观测值时，要先确定误差的符号约定。

早期归档取了数表的末行，MooNMD 末行对应 4.039896 s、圆度 0.4436783，使“模拟减发表值”的误差偏大 0.070691607。TP2D 末行在 3.0002 s，对应偏差为 −0.000020。重算覆盖三组参考的五种网格和六个耦合末态场。用上面两个 MooNMD 采样点手算插值，再与归档中的发表值核对。

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_matched_plic_circularity.py "$d/hysing_case2_perimeter_observers.json" ff-angular/src/assets/files/bubble2 "$d"/case2_curvature_resolved_history_24.json "$d"/case2_resolved_elvira_history_24.json "$d"/case2_resolved_lvira_history_24.json "$d"/case2_transport_youngs_history_32.json "$d"/case2_transport_elvira_history_32.json "$d"/case2_resolved_lvira_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_matched_plic_circularity.json
```

[三组轮廓的观测误差](artifacts/leg_hysing/hysing_matched_plic_circularity.json) · [六条耦合轨迹的圆度误差分解](HYSING-TRANSPORT-CIRCULARITY-BIAS.md)
