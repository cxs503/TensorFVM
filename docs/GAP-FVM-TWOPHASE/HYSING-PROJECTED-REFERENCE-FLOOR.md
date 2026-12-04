# 三组外部气泡轮廓不同，平均搬运距离最低能到多少？

Hysing 工况二在 1 × 2 m 槽中从静止释放直径 0.5 m 的气泡。比较 3 s 的 TP2D、FreeLIFE、MooNMD 三份终态轮廓与互补分裂通量、RT0 毛细力的计算。轮廓与同一网格求交后，每行或每列的气相面积按总面积归一化。给定三个不同的一维气量分布，求任意一个候选分布与三者的平均 Wasserstein-1 距离所能达到的最小值。水平与竖直方向各自评分。

```text
沿一个轴取累计气量 q，例如 0.5
三份轮廓各给出一个位置   x₁(q)   x₂(q)   x₃(q)
取三个位置的中位数，得到该 q 下绝对距离和最小的位置
```

在每个累计质量位置 q 上，三个数到其中位数的距离之和等于最大值减最小值，也等于三个两两距离之和的一半。中位数随 q 单调，因此构成一个可实现的一维分位数函数。沿 q 积分并除以 3，便得到严格下界 **(D₁₂+D₂₃+D₁₃)/6**。计算中每一对都用位置坐标和分位数坐标独立积分核对。表中“超出”是求解器平均距离减去同网格的下界。下界适用于这些投影分布和相同权重，不能充当二维轮廓或实验误差的门槛。

| 每直径格数 | 方向 | 求解器平均距离 (mm) | 可达到的下界 (mm) | 超出 (mm) |
|---:|---|---:|---:|---:|
| 8 | x | 4.4623 | 1.2808 | 3.1815 |
| 8 | y | 54.5777 | 4.5959 | 49.9818 |
| 16 | x | 1.4155 | 1.1427 | 0.2728 |
| 16 | y | 14.4421 | 4.6005 | 9.8416 |
| 24 | x | 2.6954 | 1.1428 | 1.5526 |
| 24 | y | 8.4889 | 4.5820 | 3.9068 |
| 32 | x | 1.6017 | 1.1730 | 0.4287 |
| 32 | y | 7.1693 | 4.5841 | 2.5852 |

每直径 32 格时，竖直平均距离为 7.1693 mm，其中 4.5841 mm 是三个参考之间的分散所决定的最小值。超过下界的 2.5852 mm 给出了在此评分下尚可改善的幅度。

## 复现

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_projected_reference_floor.py ff-angular/src/assets/files/bubble2 "$d/case2_projected_transport_distance.json" >/tmp/floor.json
diff -u "$d/case2_projected_reference_floor.json" /tmp/floor.json
python -m pytest -q tests/test_hysing_projected_reference_floor.py
```

四网格后处理重复两次，输出逐字节相同。解析回归包括三个相同分布以及三个相隔半米的平移分布。

[三个成对距离及各方向误差](artifacts/leg_hysing/case2_projected_reference_floor.json) · [原始参考文件](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)
