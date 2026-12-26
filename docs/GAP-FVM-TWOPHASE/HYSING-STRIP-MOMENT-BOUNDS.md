# 知道气体重心后，一步能有多少气体穿过东面？

在 Hysing 工况二每直径 16 格、3 s 的终态中，单元（行 21、列 30，从零计）含气面积为 1.650309 mm²。终态记录给出气相面积分数 g = 0.0016899163179948662。下面固定这一气量，依次假设三个水平重心位置，比较六个 Courant 数下的面积界。三个重心都是实验输入，原始终态没有测得这些位置。

将单元归一化为单位正方形。向右平移 C 个格宽，初始位置在 x ≥ 1−C 的气体会穿过东面。若只知道 g，穿过的面积 q 介于 max(0,g+C−1) 和 min(g,C) 之间。若还知道气体重心 x̄，则归一化中心一阶矩 M = g(x̄−1/2)。设 s = 1−C。给定 q，左区放 g−q，右区放 q。把两部分都贴各自的左边界，可得最小原点一阶矩 (g−q)²/2 + sq + q²/2。都贴右边界时，最大值为 s(g−q) − (g−q)²/2 + q − q²/2。两个量必须夹住 gx̄。反解这两个二次不等式给出下表的界。用 −M 可计算西面，用竖直一阶矩可计算南北面。

| 假设重心 x̄ | C | 最小穿过面积 (mm²) | 最大穿过面积 (mm²) | 同重心圆盘 (mm²) |
|---:|---:|---:|---:|---:|
| 0.25 | 0.5 | 0.000000 | 0.823760 | 0.000000 |
| 0.50 | 0.5 | 0.002780 | 1.647529 | 0.825154 |
| 0.75 | 0.5 | 0.826549 | 1.650309 | 1.650309 |

独立对照将横坐标分箱，用每箱容积、总气量和一阶矩约束建立线性规划，再分别求最小和最大面通量。分箱包含极端排列的切分位置。18 个组合的 36 个端点与解析界最大绝对差为 5.2e-17 个单元面积。每种假设重心的圆盘解析通量都落在相应区间内。面积按 Δx² 换算，此处 Δx = 0.03125 m。

## 复现与回归

在安装了 PyTorch、NumPy、SciPy 和 pytest 的仓库根目录运行。

```bash
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_strip_moment_bounds.py "$d/case2_isolated_flux_16.json" >/tmp/moment-bounds.json
diff -u "$d/case2_strip_moment_bounds_16.json" /tmp/moment-bounds.json
python -m pytest -q tests/test_phase_strip_moment_bounds.py tests/test_hysing_isolated_flux.py
```

两次完整运行的 JSON 逐字节一致。回归覆盖极值一阶矩、空格、满格、互补条带及非法输入。此案例检验几何通量界，整槽气泡的上升速度仍需通过耦合模拟验证。

[18 组完整结果](artifacts/leg_hysing/case2_strip_moment_bounds_16.json) · [原始单元及四向输运](HYSING-ISOLATED-CELL-FLUX.md)
