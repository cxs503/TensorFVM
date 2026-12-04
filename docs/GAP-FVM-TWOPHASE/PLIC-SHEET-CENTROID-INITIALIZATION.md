# 薄气层的方向也要从体积分数估计时，误差会怎样变化？

沿用 4 mm 气层、两个法向角和两个输运网格。子单元只提供气相面积，先将各子单元的气相质心放在子单元中心，按面积加权求父单元的近似质心，再对每个 3 × 3 父单元邻域内的占据质心做加权直线拟合，取垂线作为气层法向。归档记录每个观测区内能分辨方向的混合单元数。

在相同子单元面积上，用给定精确法向和本地估计法向分别定位两条界面并构造初始矩。两者均使用相同的基于矩的输运推进至 0.02 s。角度误差在物理坐标中计算，忽略法向的正负号。

表中对两个倾角分别计算误差，再取较大值。观察即使法向角误差较小，子单元面积恢复的矩是否足以控制终态输运误差。独立参考为平移前后逐单元裁剪得到的多边形面积与一阶矩。

| 输运网格 | 每方向子单元数 | 最大法向偏差 (°) | 给定方向的面积 L1 (%) | 估计方向的面积 L1 (%) |
|---|---:|---:|---:|---:|
| 24 × 40 | 2 | 14.998 | 47.779 | 52.765 |
| 24 × 40 | 4 | 2.9885 | 15.124 | 40.377 |
| 48 × 80 | 2 | 9.9048 | 55.183 | 56.617 |
| 48 × 80 | 4 | 1.7868 | 13.08 | 54.659 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_sheet_centroid_initialization.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_sheet_centroid_initialization.json
```

[子单元初始化与终态误差](artifacts/leg_hysing/plic_sheet_centroid_initialization.json) · [已知气层法向对照](PLIC-SHEET-BAND-INITIALIZATION.md)
