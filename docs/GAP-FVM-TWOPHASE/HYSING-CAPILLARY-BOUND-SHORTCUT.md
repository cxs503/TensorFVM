# 同一条气泡轨迹需要多少次黏性上界迭代？

在 Hysing 的 1 m × 2 m 水槽中让直径 0.5 m 的气泡从静止上升 3 s。使用 SI 单位，每直径 8 格，比较表面张力分别为 24.5 和 1.96 N/m 的标准工况一、二。

显式应力算子的每轮正对角缩放都会保留迄今最小的谱半径上界。若当前界给出的扩散步长已经允许采用毛细步长，而且与对流共同消耗的稳定性预算也足够，后续缩放无法改变接受步长。

对照轨迹在每一步都执行四次缩放。复现实验独立推进两套场，逐步核对候选步长、体积分数、两个面速度分量及压力。表中统计实际跳过的缩放次数；运行时间受设备和其他计算开销影响。

练习：用表中的跳过次数除以原缩放次数，计算两个工况各自节省的比例，再用三秒轨迹的稳定性约束分类解释差异。

| 工况 | 时间步数 | 原缩放次数 | 跳过次数 | 最大步长差 (s) | 最大压力差 (Pa) |
|---:|---:|---:|---:|---:|---:|
| 1 | 151 | 604 | 604 | 0 | 0 |
| 2 | 665 | 2660 | 0 | 0 | 0 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for c in 1 2; do python scripts/verify_hysing_capillary_shortcut.py --case "$c" --cells 8 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case_capillary_bound_shortcut.json; done
```

[Hysing 等人的工况定义](https://doi.org/10.1002/fld.1934)

[两条对照轨迹的误差和缩放计数](artifacts/leg_hysing/case_capillary_bound_shortcut.json)
