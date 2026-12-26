# 在输运中保留圆心，能减少多少小气泡的错置面积？

周期网格上的等面积圆盘取自 Hysing 工况二一个孤立混合单元的气量。单元宽 0.03125 m，圆盘气量 1.650309 mm²。对比两种一阶矩输运，均按 x 后 y 的顺序分扫，并逐步对照精确平移圆盘。三种总位移分别为向东一格、向南一格和两轴各一格。相同总位移各用 1、2、4、8 步完成。

新算法从孤立格的面积和一阶矩恢复圆心，以等面积圆盘重构；只有周围八格为空、整个圆盘能放入供体格时才采用。每次扫掠传递圆弓的面积和两个一阶矩，再把矩换算到接收格坐标。设沿某轴的位移为 δ、越过面的面积为 A、供体格心原点下的矩为 M，则接收格中同一部分的矩为 M+A(δ−sgn δ)，切向分量不变。跨面后可能有多个相邻混合单元，此时使用现有的一阶矩输运。

| 总位移（格） | 子步 | 常规一阶矩终态错置气量 (%) | 圆盘一阶矩终态错置气量 (%) | 圆盘一阶矩最大重心误差（格） |
|---|---:|---:|---:|---:|
| (1, 0) | 1 | 0.0000 | 0.0000 | 0 |
| (1, 0) | 2 | 49.9154 | 0.9429 | 1.78e-15 |
| (1, 0) | 4 | 57.7699 | 25.5476 | 1.78e-15 |
| (1, 0) | 8 | 60.7027 | 33.4972 | 3.97e-15 |
| (0, -1) | 1 | 0.0000 | 0.0000 | 1.78e-15 |
| (0, -1) | 2 | 24.9789 | 0.9429 | 1.78e-15 |
| (0, -1) | 4 | 50.7464 | 25.5476 | 3.55e-15 |
| (0, -1) | 8 | 57.9025 | 33.4972 | 4.44e-14 |
| (1, 1) | 1 | 0.0000 | 0.0000 | 0 |
| (1, 1) | 2 | 62.3047 | 25.2110 | 1.04e-13 |
| (1, 1) | 4 | 68.8974 | 37.1118 | 8.19e-14 |
| (1, 1) | 8 | 64.9006 | 38.7602 | 8e-14 |

终态错置面积取各格气相面积偏差绝对值之和的一半。对角线八步时，孤立圆盘重构减少了错置气量，仍有可见的形状误差。这里的试验规定了速度和圆盘初态；该重映射算子尚待非均匀流场的验证。

## 复现

两种算法各跑两次，对比逐步质量、重心、格内一阶矩与错置面积的完整汇总。回归覆盖正负位移、跨周期缝、偏心初态以及相邻混合格。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for mode in split split_disk; do
  python scripts/verify_hysing_isolated_moment_translation.py "$d/case2_isolated_disk_translation_16.json" --transport "$mode" >"/tmp/disk-$mode.json"
done
python -c 'import json,sys; from pathlib import Path; d=json.loads(Path(sys.argv[1]).read_text()); assert all(d[k]==json.loads(Path("/tmp/disk-"+k+".json").read_text()) for k in d)' "$d/case2_offset_disk_moment_remap.json"
python -m pytest -q tests/test_isolated_disk_moment_remap.py tests/test_disk_strip_moments.py
```

[两种方法的完整量化对照](artifacts/leg_hysing/case2_offset_disk_moment_remap.json) · [解析圆弓的一阶矩](HYSING-OFFSET-DISK-STRIP-MOMENTS.md)
