# 改变界面法向重构，气量分布在哪个方向更接近参考？

Hysing 工况二，气泡直径 0.5 m，每直径 24 格。固定 RT0 毛细力、已解析供体曲率与普通分裂通量，选取采用 Youngs、ELVIRA、LVIRA 界面法向的三条 3 s 完整计算。输运时，界面法向决定混合单元内直线的方向，进而影响有多少气体穿过各面。要检验这种改变，分别把终态气相按行、列汇总，与三组独立参考轮廓在相同网格上得到的气量分布比较。

```text
混合单元内的气液分界线 → 输运使用的各面气量 → 3 s 气相分布
                                           ├ 按列求和 → 水平距离
                                           └ 按行求和 → 竖直距离
```

下面的一维 Wasserstein-1 距离按各自气体总面积归一化，分别在位置坐标和累计质量坐标上积分核对。距离越小，表示沿该轴搬运气量以匹配外部轮廓所需的平均距离越短。

| 输运法向 | 外部参考 | 水平距离 (mm) | 竖直距离 (mm) |
|---|---|---:|---:|
| youngs | TP2D | 1.4678 | 5.1033 |
| youngs | FreeLIFE | 4.1990 | 15.4397 |
| youngs | MooNMD | 2.4210 | 4.9233 |
| elvira | TP2D | 1.1585 | 4.9891 |
| elvira | FreeLIFE | 2.4131 | 15.4682 |
| elvira | MooNMD | 0.6071 | 5.4772 |
| lvira | TP2D | 1.1637 | 4.6651 |
| lvira | FreeLIFE | 2.3805 | 15.7034 |
| lvira | MooNMD | 0.5808 | 5.3408 |

三组水平距离均在 ELVIRA 或 LVIRA 下减小。例如对 MooNMD，从 Youngs 的 2.4210 mm 降至 LVIRA 的 0.5808 mm；同一比较的竖直距离却从 4.9233 mm 增至 5.3408 mm。对 TP2D，LVIRA 将竖直距离从 5.1033 mm 降至 4.6651 mm。因此需要按参考和方向分别报告收益。该比较覆盖单一网格，尚不足以给出网格收敛阶或更改默认方法。

## 复现回归

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_projected_distance.py --compare-normals ff-angular/src/assets/files/bubble2 "$d"/case2_{curvature_resolved,resolved_elvira,resolved_lvira}_history_24.json >/tmp/normal-distance.json
diff -u "$d/case2_transport_normal_distances_24.json" /tmp/normal-distance.json
python -m pytest -q tests/test_hysing_projected_distance.py
```

两次后处理结果逐字节一致，运行时核对三种法向、相同网格及求解配置、外部轮廓文件摘要。三项解析回归覆盖同形心不同分布、整体平移、空区间。

[原始气相面积、距离与形心偏差](artifacts/leg_hysing/case2_transport_normal_distances_24.json) · [气量搬运距离的推导与解析对照](HYSING-PROJECTED-TRANSPORT-DISTANCE.md)
