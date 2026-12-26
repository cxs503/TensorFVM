# 用绝对体积分数残差重构界面法向，能否改善气泡输运？

取 Hysing 工况二在 3 s 的三个独立外部轮廓，分别作为输运起点。规定气泡在 1 s 内向右移动 1/16 m、向上移动 1/32 m。对每直径 16 与 32 格，分 8 和 16 步交替作 xy、yx 分裂输运。精确终点由平移后的多边形与网格求交得到，并用初始气量的整格平移独立核对。此工况把界面输运与压力、重力、表面张力的影响分开。

```text
初始轮廓  →  规定二维速度  →  重构法向后分步输运 ─┐
    └──── 顶点作精确平移，再与网格求交 ─────────┴→ 逐格气量误差
```

在每个混合单元，候选直线保持本单元体积分数，并预测周围 3×3 单元的体积分数。elvira_l1 在有限的候选法向中选择绝对残差和较小的方向。lvira 迭代减小平方残差；新选项 lvira_l1 从 elvira_l1 的方向出发，用角度导数作局部线性近似。若第 i 项残差和导数为 rᵢ、sᵢ，则最佳角度增量为 −rᵢ/sᵢ 的加权中位数，权重为 |sᵢ|。导数为零的项对增量没有约束。每次比较原角度、半步与整步的实际绝对残差，保留最小者。四次局部细化不保证全局最优。

| 参考 | 每直径格数 | 裙部气量绝对误差 (cm²)，elvira_l1 | lvira | lvira_l1 |
|---|---:|---:|---:|---:|
| TP2D | 16 | 6.2397 | 12.7866 | 10.1079 |
| TP2D | 32 | 5.4614 | 5.8918 | 5.8178 |
| FreeLIFE | 16 | 27.1069 | 30.8885 | 27.4974 |
| FreeLIFE | 32 | 17.4895 | 21.0788 | 13.4061 |
| MooNMD | 16 | 27.8503 | 19.8957 | 25.6928 |
| MooNMD | 32 | 18.5241 | 19.2288 | 15.3664 |

按气泡平移后的裙部高度 y<0.84375 m，逐格累加气量偏差绝对值。32 格 FreeLIFE 和 MooNMD 上，新方法均改善裙部误差；16 格 MooNMD 上平方残差 LVIRA 最低。即使局部拟合目标下降，经过多步输运的全泡误差也可能增加。归档同时记录全泡气量误差、裙部轮廓对称差及净气量变化。生产默认仍为 Youngs。

## 复算

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_reference_translation.py ff-angular/src/assets/files/bubble2 --grids 16 32 --methods elvira_l1 lvira lvira_l1 --check-against "$d/case2_lvira_absolute_translation.json"
python -m pytest -q tests/test_vof_elvira.py
```

十八组输入组合运行两次并逐字节核对。单元回归使用独立多边形裁剪检验 14 种方向、三种偏移的平面法向，另检验两个扫掠顺序、镜像对称、加权中位数和平坦最优区间。耦合入口可用 `--transport-reconstruction lvira_l1`。

[逐项误差及外部文件摘要](artifacts/leg_hysing/case2_lvira_absolute_translation.json) · [三组外部轮廓](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

## 每直径 64 格的加密复算

保持相同物理位移和 Courant 数，改用 32 次交替扫掠。下表的比值为 64 格误差除以同参考、同方法的 32 格误差，均取平移后裙部气量的逐格绝对差之和。比值越小，表示本次加密带来的误差下降越多。不同参考的裙部细丝与卫星滴会改变离散难度。

| 参考 | 界面重构 | 64 格裙部误差 (cm²) | 64/32 误差比 | 64 格全泡误差 (cm²) |
|---|---|---:|---:|---:|
| TP2D | elvira_l1 | 1.51891 | 0.27812 | 3.25592 |
| TP2D | lvira | 1.51673 | 0.25743 | 3.87386 |
| TP2D | lvira_l1 | 1.69103 | 0.29066 | 3.45851 |
| FreeLIFE | elvira_l1 | 12.31743 | 0.70428 | 14.72828 |
| FreeLIFE | lvira | 13.26811 | 0.62945 | 15.70950 |
| FreeLIFE | lvira_l1 | 12.84148 | 0.95788 | 15.23591 |
| MooNMD | elvira_l1 | 12.38031 | 0.66833 | 24.56580 |
| MooNMD | lvira | 9.83316 | 0.51138 | 21.94447 |
| MooNMD | lvira_l1 | 12.46235 | 0.81101 | 24.87598 |

沿用上节的环境、参考目录与 d 变量：

```bash
python scripts/verify_hysing_reference_translation.py ff-angular/src/assets/files/bubble2 --grids 64 --methods elvira_l1 lvira lvira_l1 --check-against "$d/case2_lvira_absolute_translation_64.json"
```

独立运行两次所得 JSON 逐字节一致。目标轮廓按单元精确积分，并与整数网格平移的初始气量再作一次独立核对。

[64 格九组原始误差与参考摘要](artifacts/leg_hysing/case2_lvira_absolute_translation_64.json)

上述初版数据使用求解器 a70e51e。[修正后的重构与九组平移复算](HYSING-LVIRA-NORMAL-COVARIANCE.md)
