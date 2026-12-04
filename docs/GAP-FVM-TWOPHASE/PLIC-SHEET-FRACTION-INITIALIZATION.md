# 只有子单元气相体积分数时，4 mm 气层的一阶矩能恢复到什么精度？

沿用 4 mm 气层、−27° 和 63° 两个法向角，以及 0.02 s 内的相同物理位移。输运使用 24 × 40 或 48 × 80 网格。初始化时，另将每个输运单元沿两个方向细分 1、2 或 4 倍，从独立多边形裁剪取得每个子单元的精确气相体积分数。

先假定气相在子单元内均匀，再尝试用 ELVIRA 重构子单元内的单个平面。两种方法都把气相面积与一阶矩变换回父单元中心并求和。用直接裁剪父单元得到的解析结果检查初始气相面积与矩，然后按同一个基于矩的输运方法推进。

表中为两个倾角里较大的终态面积相对 L1 误差。对照归档中的初始最大矩误差，观察增加初始化分辨率后，初始矩与终态误差是否同时改善。上一节直接提供精确初始矩，本节只从面积数据恢复单元内的位置分布。

| 输运网格 | 每方向子单元数 | 均匀分布 (%) | ELVIRA (%) |
|---|---:|---:|---:|
| 24 × 40 | 1 | 88.124 | 42.147 |
| 24 × 40 | 2 | 47.396 | 40.684 |
| 24 × 40 | 4 | 41.134 | 40.013 |
| 48 × 80 | 1 | 77.276 | 50.357 |
| 48 × 80 | 2 | 61.045 | 50.164 |
| 48 × 80 | 4 | 56.409 | 54.718 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_sheet_fraction_initialization.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_sheet_fraction_initialization.json
```

[子单元初始化与终态误差](artifacts/leg_hysing/plic_sheet_fraction_initialization.json) · [精确初始矩对照](PLIC-SHEET-MOMENT-REFINEMENT.md)
