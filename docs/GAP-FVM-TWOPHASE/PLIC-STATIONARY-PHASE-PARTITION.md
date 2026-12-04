# 液气界面没有法向流动时，输运能保持每个纯相单元吗？

取 1 m × 1 m 方槽，流函数为 0.03 sin(2πx) sin(2πy) m²/s。从网格顶点流函数差分得到面速度，离散散度为零。上下两个半槽分别充满液体和气体，分隔线位于 y = 0.5 m，整条线的法向速度为零。因此任一时刻的精确解就是初始相分布。

在 16 × 16、32 × 32 两种网格上，最大方向 Courant 数取 0.27。每次推进 40 步，交替扫掠方向，分别取 x 或 y 为初始方向。比较三种 PLIC 法向。原算法先用液相通量更新，再加压缩修正。新选项在液体占优的单元先计算每个面的气相通量，再求两面的通量差。单向纯液供体直接给出整面流量。此处使用精确纯相判定，无需选择相分数阈值。

下表对三种法向和两种起始顺序分别取最大值。用归档检查液相面积的带符号误差、单元气相通量收支和偏离解析解的单元数。Hysing 的 RT0 命令行可用 --complementary-split-flux 启用该选项；上升速度与裙部形状还须用耦合轨迹验收。

| 每边格数 | 更新方式 | 偏离解析解的单元数 | 最大相分数误差 | 最大单元收支残差 |
|---:|---|---:|---:|---:|
| 16 | 原更新 | 38 | 4.55191e-15 | 2.22045e-16 |
| 16 | 互补通量 | 0 | 0 | 3.81639e-17 |
| 32 | 原更新 | 147 | 4.55191e-15 | 2.498e-16 |
| 32 | 互补通量 | 0 | 0 | 5.0307e-17 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_stationary_phase_partition.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_stationary_phase_partition.json
python -m pytest -q tests/test_plic_complementary_split_flux.py
```

[24 组纯相界面输运误差](artifacts/leg_hysing/plic_stationary_phase_partition.json) · [微量相对圆度测量的影响](HYSING-MATCHED-PLIC-CIRCULARITY.md)
