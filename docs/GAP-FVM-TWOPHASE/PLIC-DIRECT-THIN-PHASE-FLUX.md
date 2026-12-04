# 极薄气层沿网格面平移时，扫过面的气体体积能保留多少有效数字？

取均匀单位方格，界面与主流平行。在混合单元内气层占 2⁻⁸、2⁻²⁴、2⁻³² 或 2⁻⁴⁸；平移不改变任一单元的相分数。一个面的带符号气体通量等于带符号 Courant 数乘气层体积分数，单位为一个单元的面积。该矩形交叠公式独立于 PLIC 重构。

分别沿两个坐标轴取正向、负向速度和四档步长。原互补更新用总面通量减去液相通量，新选项使用离迎流面的距离作为积分坐标，分别积分液相和气相半平面，并以实际非零相分数重构截距。两组对照均由真实输运入口读取面通量账本。

先看正负方向是否对称，再将通量误差除以解析气相通量。极小步长时，即使总相场保持不动，旧的面通量仍可偏离解析值。此处的解析结论适用于平面薄层；带表面张力的气泡另用从静止推进的耦合轨迹验证。

| 气层占比 | 样本数 | 原互补通量最大相对误差 | 新积分最大相对误差 |
|---:|---:|---:|---:|
| 2^−8 | 16 | 255 | 0 |
| 2^−24 | 16 | 1.67772e+07 | 0 |
| 2^−32 | 16 | 4.29497e+09 | 0 |
| 2^−48 | 16 | 2.81475e+14 | 0 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_plic_thin_phase_flux.py --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/plic_thin_phase_flux.json
python -m pytest -q tests/test_plic_complementary_split_flux.py
```

[64 组薄层面通量解析对照](artifacts/leg_hysing/plic_thin_phase_flux.json) · [微量相对圆度测量的影响](HYSING-MATCHED-PLIC-CIRCULARITY.md)
