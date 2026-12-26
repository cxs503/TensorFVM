# 气泡上升三秒内，哪一项稳定性约束决定时间步长？

Hysing 两种工况使用同一水槽、0.5 m 气泡和 1000 kg/m³ 液体。工况一与二的表面张力分别为 24.5 和 1.96 N/m。用 SI 单位从静止积分到 3 s，每个接受步都保存当前起点的主导约束发生切换的时刻。

令 h 为网格间距。毛细候选为 0.5√(ρh³/(2πσ))。对流与黏性共用显式更新的预算，联合候选是 1/(Umax/(0.4h)+R/2)，其中 R 取当前离散应力算子的黏性上界。用原上界及四次正对角缩放分别重算，相同状态下逐步校核两个候选的较小值与实际求解器估计。

表中时间是对应约束实际推进的物理秒数。最后一步按剩余时长截断，归类仍由截断前的稳定性约束决定。每行两种时长之和应为 3 s；工况二还与独立单位时钟实验核对总步数。

练习：固定网格比较两个工况的毛细候选比值，再观察放宽黏性上界后毛细主导时长是否改变。在其他参数相同时，候选步长与表面张力的平方根成反比。

| 工况 | 每直径格数 | 缩放次数 | 毛细步数 | 对流与黏性步数 | 毛细主导时长 (s) | 最小候选 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0 | 151 | 0 | 3 | 19.9121 |
| 1 | 8 | 4 | 151 | 0 | 3 | 19.9121 |
| 2 | 8 | 0 | 0 | 767 | 0 | 3.57641 |
| 2 | 8 | 4 | 0 | 665 | 0 | 4.3027 |
| 1 | 16 | 0 | 427 | 0 | 3 | 7.03999 |
| 1 | 16 | 4 | 427 | 0 | 3 | 7.03999 |
| 2 | 16 | 0 | 0 | 3005 | 0 | 0.917257 |
| 2 | 16 | 4 | 0 | 2599 | 0 | 1.11111 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for c in 1 2; do for n in 8 16; do for i in 0 4; do python scripts/verify_hysing_trajectory_step_limits.py --case "$c" --cells "$n" --iterations "$i" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case_trajectory_step_limits.json; done; done; done
```

[八条轨迹与全部切换时刻](artifacts/leg_hysing/case_trajectory_step_limits.json) · [冻结场步长校核](HYSING-SI-STEP-ESTIMATOR.md) · [速度与形状的独立参考](HYSING-SCALED-VISCOUS-THREE-SECONDS.md)
