# 孤立气泡按圆弓面积输运，分成四个小步后还能走一格吗？

Hysing 工况二，取每直径 16 格的已归档场，在第 21 行、第 30 列（从零计）测得 1.650309 mm² 气相，八个邻格均为纯液体。原场保存了气量，未记录亚单元重心。为检验几何通量，这里假定初态是位于单元中心的等面积圆盘，施加规定的均匀平移速度。

实验选项 `--isolated-disk-flux` 在每次方向扫掠前检查八邻域。纯相包围的混合单元若可容纳等面积居中圆盘，就计算圆弓进入面扫掠条带的面积。在单位单元内，半径 r=√(g/π)，条带边缘距中心 d=0.5−C。当 |d|<r 时，转移面积为 r² arccos(d/r)−d√(r²−d²)。相标号互换时同样适用。靠域边的单元、含混合邻格的单元以及圆盘放不下的单元沿用原平面重构。圆盘的定义使用归一化单元坐标。

六个 Courant 数分别向东、西、南、北做单步试验，24 个面通量相对解析圆弓面积的最大绝对差为 2.12e-16 mm²。C=0.5 时每个方向各送出 0.825154 mm²。随后让同一团气体向东平移一整个格宽，将总时间分成 1、2、4、8 步。精确终态由初态逐格平移得到，精确重心位移始终为 1 格。

| 每步 C | 步数 | 平面重构重心位移（格） | 圆盘重构重心位移（格） | 平面错置面积 (mm²) | 圆盘错置面积 (mm²) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1.000000 | 1.000000 | 0.000000 | 0.000000 |
| 0.5 | 2 | 2.000000 | 1.000000 | 1.650309 | 0.000000 |
| 0.25 | 4 | 4.000000 | 0.000000 | 1.650309 | 1.650309 |
| 0.125 | 8 | 8.000000 | 0.000000 | 1.650309 | 1.650309 |

错置面积等于计算气量场与精确平移场之差的绝对值求和再除以二。每个分步均守恒。在 C=0.25 时第一次扫掠够不到居中圆盘，单元气量保持原值；下一步又在同一位置重建圆盘，因而出现停滞。这项局部闭合可作为方向对称性的实验对照，重复输运还需要保存亚单元位置信息。整槽 Hysing 的上升速度与裙部仍需单独和公开基准比较。

## 复现与回归

两次独立测量的所有结果逐字节一致。在仓库根目录运行：

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_isolated_flux.py "$d/case2_complementary_split_16_history.json" --isolated-disk-flux > /tmp/disk.json
diff -u "$d/case2_isolated_disk_translation_16.json" /tmp/disk.json
python -m pytest -q tests/test_isolated_disk_flux.py tests/test_hysing_isolated_flux.py tests/test_plic_complementary_split_flux.py
```

[通量、面积误差与原场 SHA-256](artifacts/leg_hysing/case2_isolated_disk_translation_16.json) · [原平面重构对照](HYSING-ISOLATED-CELL-FLUX.md)

[每直径 8 格的整槽 Hysing 轨迹对孤立单元通量有多敏感？](HYSING-ISOLATED-DISK-CASE2-8.md)

[携带一阶矩后，小气泡的重心和轮廓能同时跟上平移吗？](HYSING-ISOLATED-MOMENT-TRANSLATION.md)

[每直径 16 格的整槽 Hysing 轨迹对孤立单元通量有多敏感？](HYSING-ISOLATED-DISK-CASE2-16.md)
