# 增加气相面积的一阶矩后，4 mm 薄气层的输运误差还有多大？

取上节误差最大的 4 mm 气层，保持两个倾角、速度 (0.555, −0.115) m/s、0.02 s 终点和内部观测范围。网格由 24 × 40 加密到 96 × 160。初始面积与相对单元中心的一阶矩均用方形裁剪出的多边形积分，平移后的参考独立使用相同的几何积分。

对照两种重构。第一种直接给出直气层法向，将物理法向分量分别乘以单元宽、高后归一化。第二种只给出面积与两个一阶矩分量，由求解器估计气层方向。每步都将一阶矩变换到接收单元中心。

下表对两个倾角取较大的相对面积 L1 误差，百分数以精确观测区域气相面积为分母。单平面 ELVIRA 取自上一节相同工况。结合 JSON 核对最大单元分数与一阶矩误差。该试验给出了精确初始一阶矩并采用均匀速度，进入耦合气泡求解器后仍需验证矩的初始化与演化。

| 加密倍数 | 单平面 ELVIRA (%) | 给定法向与矩 (%) | 从矩估计气层 (%) |
|---:|---:|---:|---:|
| 1 | 42.972 | 2.4522e-13 | 2.4845e-13 |
| 2 | 48.149 | 3.2067e-13 | 3.4659e-13 |
| 4 | 28.361 | 8.5273e-13 | 8.4891e-13 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_sheet_moment_refinement.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_sheet_moment_refinement.json
```

[气层面积与一阶矩输运误差](artifacts/leg_hysing/plic_sheet_moment_refinement.json) · [单平面气层输运对照](PLIC-OBLIQUE-SHEET-REFINEMENT.md)
