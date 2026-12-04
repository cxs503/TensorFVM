# 加密矩形网格后，能否准确输运固定厚度的斜气层？

在 0.72 m × 0.40 m 区域内建立厚度为 4、12、30 mm 的直气层。气层法向与水平轴夹角为 −27° 或 63°。速度为 (0.555, −0.115) m/s，各级网格使用相同物理速度，推进到 0.02 s。

粗网格为 24 × 40 个单元，两个方向同时加密至两倍和四倍。分别推进 1、2、4 步，保持 Courant 数和物理位移一致。气层在每个单元内的精确面积等于两个平行半平面面积之差。只统计同一内部区域，x 范围为 0.12 至 0.60 m，y 范围为 0.04 至 0.36 m。

表中为单元气相面积绝对误差之和除以该区域精确气相面积，对两个角度取最大值。先固定厚度，观察加密时各方法的变化，再固定网格比较不同厚度。JSON 中还可对照带符号误差，检查局部增减能否相互抵消。这项试验隔离了输运误差，真实气泡还受到曲率和压力耦合影响。

| 气层厚度 (mm) | 加密倍数 | Youngs (%) | ELVIRA (%) | LVIRA (%) |
|---:|---:|---:|---:|---:|
| 4 | 1 | 38.389 | 42.972 | 38.27 |
| 4 | 2 | 49.491 | 48.149 | 49.713 |
| 4 | 4 | 50.926 | 28.361 | 31.079 |
| 12 | 1 | 23.24 | 25.974 | 26.539 |
| 12 | 2 | 6.4514 | 4.1296 | 2.7589 |
| 12 | 4 | 0.30955 | 0.29078 | 4.2802e-10 |
| 30 | 1 | 0.91136 | 1.3683 | 0.0164 |
| 30 | 2 | 0.090783 | 2.1134e-13 | 2.116e-13 |
| 30 | 4 | 0.04204 | 2.118e-13 | 2.1184e-13 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_oblique_sheet_refinement.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_oblique_sheet_refinement.json
```

[18 个工况的气层输运误差](artifacts/leg_hysing/plic_oblique_sheet_refinement.json) · [单个斜界面的平移对照](PLIC-OBLIQUE-RECTANGULAR-TRANSPORT.md)
