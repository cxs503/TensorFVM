# Hysing 两工况的独立参考随发布级别变化多少？

公开的 TP2D、FreeLIFE、MooNMD 除最细解外还包含较粗的时间序列。本案例检验选用最细参考时，发布级别本身会给比较带来多大差异。取两个工况的 22 份速度、质心高度与圆度表，在每组内部比较所有相邻级别，同时比较 TensorFVM 与每对中较细一级的结果。输出保存每份输入的 SHA-256。

两个工况均为 1 × 2 m 封闭水槽，初始气泡直径 0.5 m、圆心 (0.5, 0.5) m，从静止启动，重力加速度 0.98 m/s²。工况一液气密度为 1000/100 kg/m³，动力黏度 10/1 Pa·s，表面张力 24.5 N/m；工况二依次为 1000/1、10/0.1 和 1.96。两条归档求解轨迹均为每直径 48 格、整槽、RT0 毛细项。工况一使用 ELVIRA 输运，工况二使用 Youngs。各轨迹只与相同工况的公开数据比较。

在共同 SI 时钟上分段线性插值，用两条轨迹的全部采样时刻和窗口端点精确积分平方差。若一段两端误差为 a、b，则平方差积分为 Δt(a²+ab+b²)/3。统一采用 [0.0125,1.5]、[1.5,3] s 两个计分窗，最粗 FreeLIFE 表从 0.0125 s 开始。工况二 MooNMD 的 2 级记录止于 2.105454 s，该对的后窗按实际终点截断并标记。下表只列数据完整的最后两个级别在后窗的比较。两级差只描述已发布解的变化，无法单独确定连续解误差或收敛阶。


| 工况 | 外部解 | 最后两个级别 | 参考间速度 RMS (mm/s) | TensorFVM 对最细级速度 RMS (mm/s) | 参考间圆度 RMS | TensorFVM 对最细级圆度 RMS |
|---:|---|---|---:|---:|---:|---:|
| 1 | TP2D | 6 → 7 | 0.1675 | 0.1554 | 0.000092 | 0.001299 |
| 1 | FreeLIFE | 2 → 3 | 0.2365 | 0.3422 | 0.001297 | 0.001370 |
| 1 | MooNMD | 3 → 4 | 0.0571 | 0.1611 | 0.000118 | 0.001250 |
| 2 | TP2D | 7 → 8 | 2.7953 | 4.1615 | 0.015255 | 0.135790 |
| 2 | FreeLIFE | 2 → 3 | 6.0812 | 6.0217 | 0.018631 | 0.227673 |
| 2 | MooNMD | 3 → 4 | 0.1177 | 1.4216 | 0.002199 | 0.192580 |

工况二中，FreeLIFE 自身最后两级的速度差与 TensorFVM 对其最细级的差接近。MooNMD 的两级速度差明显更小。三个组的圆度均显示 TensorFVM 与最细解的差大于最后一次参考细化的变化。这为继续检验薄裙部的周长重建与形状输运提供了独立的误差尺度。

## 复算

在装有 TensorFVM 开发依赖的仓库根目录运行。两次后处理输出逐字节一致。测试以分段线性三角波验证积分与单位换算，并核对越出覆盖区间时的行为。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_external_refinement.py ff-angular/src/assets/files/bubble2/quantities "$d/case1_height_circular_resolved_extension_elvira_history_48.json" "$d/case2_transport_youngs_history_48.json" > /tmp/published_refinement.json
diff -u "$d/published_refinement.json" /tmp/published_refinement.json
python -m pytest -q tests/test_hysing_external_refinement.py tests/test_hysing_peak_sampling.py
```

[全部级别、三项误差及数据摘要](artifacts/leg_hysing/published_refinement.json) · [原始发布文件](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2/quantities)

[用相同方法检查末态参考轮廓](HYSING-PUBLISHED-SHAPE-LEVELS.md)

[检验绝对气体面积与相对首样本的漂移](HYSING-AREA-CONSERVATION.md)

[检验三个求解网格能否预测第四个网格](HYSING-HELDOUT-REFINEMENT.md)
