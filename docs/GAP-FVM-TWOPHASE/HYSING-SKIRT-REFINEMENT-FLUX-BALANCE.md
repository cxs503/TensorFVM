# 网格从 24 格加密到 32 格，气泡裙部带为什么失去气体？

Hysing 工况二从静止圆泡推进至 3 s。每个网格对 13 个固定物理高度带累计整个过程的向上和向下气相通量。先用初始气量、净流入、压缩和限幅修正复原末态气量，再同单独归档的末态相分数场积分逐带核对。对两套网格分别闭合后，以 32 格减 24 格。整个过程的起止时刻相同，中间自适应步长可以不同。

在 0.625–0.6875 m 高度带，独立轮廓 TP2D、FreeLIFE、MooNMD 给出的气量分别为 4.484、18.163、7.835 cm²。24 格两种法向的结果都在三个参考值之上；32 格两者都落在参考值之下。表中通量项带有对带内气量的符号：下边流入和上边回流为正，下边流出和上边流出为负。

将下边两项相加，再将上边两项相加。Youngs 的下边净变化约 −3.88 cm²，上边约 −14.38 cm²；ELVIRA 的下边约 +2.47 cm²，上边约 −20.27 cm²。两种法向的气量下降主要来自上边界的净输运变化。已发表轮廓只约束末态气量，通量分项用离散质量守恒核验。

面积单位均为 cm²。

| 输运法向 | 24 格气量 | 32 格气量 | 下边向上项变化 | 下边向下项变化 | 上边向上项变化 | 上边向下项变化 |
|---|---:|---:|---:|---:|---:|---:|
| youngs | 18.25781 | 0.00000 | -28.83647 | +24.95677 | +15.04300 | -29.42111 |
| elvira | 19.68873 | 1.89364 | -34.86686 | +37.34125 | +6.71647 | -26.98594 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_grid_transfer_balance.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_grid_transfer_balance.json
```

[全部 13 个高度带的通量、修正和独立气量参考](artifacts/leg_hysing/case2_grid_transfer_balance.json) · [24 格轨迹复算](HYSING-RESOLVED-BAND-TRANSFERS-24.md) · [32 格轨迹复算](HYSING-RESOLVED-BAND-TRANSFERS-32.md) · [三组独立轮廓积分](HYSING-SKIRT-BAND-THREE-GRIDS.md)
