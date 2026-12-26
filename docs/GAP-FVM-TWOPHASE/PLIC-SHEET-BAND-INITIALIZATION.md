# 已知薄气层方向时，能否由子单元面积恢复两条界面？

使用 4 mm 直气层，保持上一节的初始面积、两种倾角、两个输运网格和 0.02 s 物理终点。每个输运单元给出一个气层法向与 2×2 或 4×4 个细格的气相面积。方向用父单元坐标表示，法向整体反向应得到同一个几何区域。

假设某个子单元只与其中一条界面相交，它的面积可以反推出这一条界面的位置。由父单元总气量解出另一条界面，再用全部子单元面积检查候选解。两条界面之间的区域给出初始一阶矩。父单元面积和子单元拟合残差分别检查。子单元观测不足时，多组界面仍可能产生相同面积。

用相同的基于矩的输运方法推进，从独立几何积分计算终态相对面积 L1 误差。表中对两个倾角取较大值，并列出上一节逐个子单元使用 ELVIRA 重构的结果。对照子单元残差与终态误差，可以检验局部面积的吻合能否保证输运精度。

| 输运网格 | 每方向子单元数 | 逐子单元 ELVIRA (%) | 父单元双界面 (%) |
|---|---:|---:|---:|
| 24 × 40 | 2 | 40.684 | 47.779 |
| 24 × 40 | 4 | 40.013 | 15.124 |
| 48 × 80 | 2 | 50.164 | 55.183 |
| 48 × 80 | 4 | 54.718 | 13.08 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_sheet_band_initialization.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_sheet_band_initialization.json
```

[子单元初始化与终态误差](artifacts/leg_hysing/plic_sheet_band_initialization.json) · [逐子单元重构对照](PLIC-SHEET-FRACTION-INITIALIZATION.md)
