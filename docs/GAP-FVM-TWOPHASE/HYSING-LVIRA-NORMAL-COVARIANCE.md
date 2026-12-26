# 把气泡左右翻转后，界面法向为何也要随之翻转？

从 Hysing 工况二互补通量的四个 3 s 终态读取液相分数。冻结同一份场，分别交换气液标签、左右反射和转置网格，然后重新用绝对残差 LVIRA 拟合。三个独立的几何关系给出了检查标准：交换气液后法向取反；左右反射只翻转横向分量；转置交换两个分量。以原取向比较对应法向的欧氏距离，单位法向完全相反时该量为 2。判为混合单元的条件是液相分数严格介于 10⁻⁶ 和 1−10⁻⁶ 之间。

```text
原液相分数场 → 重构 → 原法向
      ↓ 左右反射            ↑ 将新法向映回原坐标
反射后的液相分数场 → 重构 → 新法向
```

角度细化通过数值导数构造加权中位数。两个候选方向贡献近乎相同的权重时，导数舍入可能改变所选角度。修正中，当累计权重与总权重的一半相差不超过相对平方根机器精度时取中位区间的中点；绝对残差相等到舍入精度时优先保留较小步长。单轴反射对称且轴向梯度已确定时，取沿对称轴的法向。以下每格先取所有混合单元的最大误差，再对三种变换取最大值。

| 每直径格数 | 混合单元 | 邻接八格完全相同的单元 | 修正前最大差 | 修正后最大差 | 修正后剔除该退化情形的最大差 |
|---:|---:|---:|---:|---:|---:|
| 8 | 66 | 0 | 0.476383 | 4.73631e-12 | 4.73631e-12 |
| 16 | 98 | 1 | 2 | 2 | 2.0664e-12 |
| 24 | 175 | 0 | 0.282612 | 3.28938e-12 | 3.28938e-12 |
| 32 | 192 | 0 | 1.99933 | 3.6475e-12 | 3.6475e-12 |

16 格计算中一个混合单元的八个邻居全部充满液体，中心留下少量气体。这种 3×3 数据在反射与旋转后均相同，无法唯一决定非零的二维单位法向。全样本统计保留这个单元；另一列单独列出其余单元的结果。真实气泡场的镜像复算检验重构的几何一致性，跨单位耦合轨迹仍需单独比较。

另将三组外部轮廓按相同位移平移，使用修正后的重构推进至 1 s。下表为平移后裙部气量的逐格绝对误差和 (cm²)。参考为直接平移并与网格相交的多边形，终点也以初始气量的整格平移独立核对。

| 外部轮廓 | 16 格 | 32 格 | 64 格 |
|---|---:|---:|---:|
| TP2D | 9.51243 | 6.13429 | 1.84455 |
| FreeLIFE | 24.21071 | 15.03613 | 10.27018 |
| MooNMD | 19.46528 | 14.06927 | 8.02623 |

## 复现回归

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_normal_covariance.py "$d"/case2_complementary_split_{8,16,24,32}_history.json >/tmp/after.json
diff -u "$d/case2_lvira_covariance_after.json" /tmp/after.json
git worktree add --detach /tmp/tensorfvm-prior a70e51e960b2625203552269e81a95e27235bf98
PYTHONPATH=/tmp/tensorfvm-prior/src python scripts/verify_hysing_normal_covariance.py "$d"/case2_complementary_split_{8,16,24,32}_history.json >/tmp/before.json
diff -u "$d/case2_lvira_covariance_before.json" /tmp/before.json
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_reference_translation.py ff-angular/src/assets/files/bubble2 --methods lvira_l1 --grids 16 32 64 --check-against "$d/case2_lvira_covariance_translation.json"
python -m pytest -q tests/test_vof_elvira.py
```

每份 JSON 已由两次运行逐字节核对。修正仅用于 lvira_l1。

[修正前](artifacts/leg_hysing/case2_lvira_covariance_before.json) · [修正后](artifacts/leg_hysing/case2_lvira_covariance_after.json) · [九组平移结果](artifacts/leg_hysing/case2_lvira_covariance_translation.json)

[修正反射对称性后，完整气泡轨迹的单位偏差会怎样变化？](HYSING-LVIRA-COVARIANCE-CASE2-8.md)

[邻格都充满液体时，一个混合单元会送出多少气体？](HYSING-ISOLATED-CELL-FLUX.md)
