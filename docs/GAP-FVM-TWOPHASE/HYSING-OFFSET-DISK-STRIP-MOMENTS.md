# 偏心气泡越过单元面时，带走多少面积和一阶矩？

在每直径 16 格的 Hysing 工况二归档中，一个孤立单元有 1.650309 mm² 气相。取同面积圆盘，假设局部圆心分别为 (0.25, 0.625)、(0.5, 0.5) 和 (0.75, 0.375)，坐标单位是格宽。沿四个面方向，依次截取零宽、略小于半圆、半圆、略大于半圆及整格宽的条带，共 60 个几何工况。

设扫掠方向指向所选面，条带内边界沿该方向距圆心的有符号距离为 d。若 |d|<r，圆弓面积 A=r² arccos(d/r)−d√(r²−d²)。以圆心为原点，弓形沿扫掠方向的一阶矩为 (2/3)(r²−d²)³ᐟ²，切向分量为零。换到格心原点时还要加上 A 乘以圆心相对格心的偏移。空条带的两矩为零，覆盖整盘时保留整盘的偏心矩。面积以 Δx² 换算，这里的正方格一阶矩以 Δx³ 换算。

参考算法对圆盘与条带的交集取竖直切片，分别积分 1、x−0.5 与 y−0.5。独立数值积分与解析公式的最大绝对误差依次为 9.76e-19 个格面积、2.17e-19 和 1.22e-19 个格宽立方。互补条带还须恢复整盘面积与偏心矩。这个算子给出已知圆心时的单面通量和随通量传输的一阶矩，整槽耦合还需要确定各步的几何状态。

## 复现

两轮独立运行的 60 组结果逐字节相同。回归覆盖空圆盘、偏心圆盘、两个坐标轴、互补面积与矩、不可容纳的几何和非法宽度。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_offset_disk_moments.py "$d/case2_isolated_disk_translation_16.json" >/tmp/cap-moments.json
diff -u "$d/case2_offset_disk_strip_moments.json" /tmp/cap-moments.json
python -m pytest -q tests/test_disk_strip_moments.py tests/test_isolated_disk_flux.py
```

[60 组面积、一阶矩和独立积分](artifacts/leg_hysing/case2_offset_disk_strip_moments.json) · [一阶矩多步输运案例](HYSING-ISOLATED-MOMENT-TRANSLATION.md)

[在输运中保留圆心，能减少多少小气泡的错置面积？](HYSING-ISOLATED-DISK-MOMENT-REMAP.md)
