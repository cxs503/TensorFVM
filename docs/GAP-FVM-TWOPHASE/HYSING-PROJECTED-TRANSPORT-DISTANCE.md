# 气泡的高度分布与参考相差多少毫米？

Hysing 工况二在宽 1 m、高 2 m 的槽中从静止释放一个直径 0.5 m 的气泡。取互补分裂通量和 RT0 毛细力算得的 3 s 终态，分别与 TP2D、FreeLIFE、MooNMD 的独立终态轮廓比较。将外部轮廓与同一网格逐格求交，所得气相面积为参考。在每个坐标方向上，求把一维气相面积分布搬运到参考分布所需的最小平均距离。

```text
  y ↑   各行气相面积 → 竖向分布 → 竖向搬运距离
    │
    └──→ x
        各列气相面积 → 横向分布 → 横向搬运距离
```

每份气相分布除以自己的总面积，使可搬运的总量均为 1。归档同时保留原始面积。假定每一行或列投影后的气相在该区间内均匀分布。沿位置积分两条累积分布函数的绝对差，即得到一维 Wasserstein-1 距离；在区间内部有符号改变时需分开积分。另沿累计质量从 0 至 1 积分两条分位数函数的绝对差，逐项核对。两个方向分别描述投影后的差异，完整二维形状还需检查界面与局部气量。

| 每直径格数 | 独立参考 | 水平距离 (mm) | 竖直距离 (mm) | 竖直形心偏差，求解器减参考 (mm) |
|---:|---|---:|---:|---:|
| 8 | TP2D | 6.465 | 54.408 | -3.563 |
| 8 | FreeLIFE | 2.683 | 53.800 | +8.805 |
| 8 | MooNMD | 4.239 | 55.525 | -4.184 |
| 16 | TP2D | 0.899 | 11.801 | +6.481 |
| 16 | FreeLIFE | 2.531 | 18.980 | +18.977 |
| 16 | MooNMD | 0.816 | 12.545 | +6.041 |
| 24 | TP2D | 1.467 | 5.104 | +3.003 |
| 24 | FreeLIFE | 4.198 | 15.439 | +15.439 |
| 24 | MooNMD | 2.420 | 4.924 | +2.565 |
| 32 | TP2D | 0.532 | 3.717 | +2.202 |
| 32 | FreeLIFE | 2.945 | 14.646 | +14.646 |
| 32 | MooNMD | 1.328 | 3.146 | +1.764 |

每直径 32 格的竖直距离对三组参考分别为 3.717、14.646、3.146 mm。对 FreeLIFE，竖直距离与形心偏差的绝对值一致到表中精度，表示分布搬运几乎都向同一方向；一般不意味着轮廓可以通过刚性平移重合。每直径 8 格对 TP2D 的形心偏差绝对值仅 3.563 mm，分布搬运距离却为 54.408 mm，方向相反的局部偏差会在形心里抵消。

## 复现回归

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_projected_distance.py ff-angular/src/assets/files/bubble2 "$d"/case2_complementary_split_{8,16,24,32}_history.json >/tmp/distances.json
diff -u "$d/case2_projected_transport_distance.json" /tmp/distances.json
python -m pytest -q tests/test_hysing_projected_distance.py
```

三种解析回归涉及整格平移、同形心的不同分布、被空区间分隔的相同分布。12 组真实场的两个方向均核对两种积分公式；重复后处理两次并逐字节比较归档。

[原始气相面积、两个方向的距离及形心偏差](artifacts/leg_hysing/case2_projected_transport_distance.json) · [独立参考文件](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

[改变界面法向重构，气量分布在哪个方向更接近参考？](HYSING-TRANSPORT-NORMAL-DISTANCES.md)

[三组外部气泡轮廓不同，平均搬运距离最低能到多少？](HYSING-PROJECTED-REFERENCE-FLOOR.md)
