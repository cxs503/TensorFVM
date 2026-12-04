# 初始气量和质心完全相同，四个单元的末位差异会怎样演化？

采用 Hysing 工况二，初始气泡直径 0.5 m，重力 0.98 m/s²，槽宽 1 m、高 2 m，初始圆心位于 (0.5, 0.5) m。液相与气相密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，表面张力 1.96 N/m。在同一 SI 单位制用 Youngs 输运、RT0 压力与相同曲率方案分别从静止推进到 3 s；每条轨迹独立估计步长。

在初始圆盘左下四分之一中寻找液相分数最接近 0.375 的混合单元，要求其关于圆心水平、垂直反射得到的四格具有相同的双精度浮点间距。按棋盘符号让每格分数变化一个 ULP（相邻可表示数间距）。程序检查差分场的每行和、每列和均严格为零，所以气体总面积及按格中心计算的一阶矩均保持。归档保存了每格变更前后的十六进制浮点数。

基准轨迹的接受步数与已有独立单位实验核对。表中两组压差均为三秒末态去均值后的最大绝对差。第一组只改变初始相分数四个末位；第二组保持给定初态，比较 SI 与气泡单位（0.5 m、0.7 m/s、1000 kg/m³），压力参考量为 490 Pa。两种扰动的来源和幅度不同，单项比值不能直接解释全部跨单位压差。

练习：检查四个十六进制数的末位和符号，重建每行、每列的零和。再查看量化记录中的末态速度、相分数、接受步数和同序时刻差，把末态场的差异与时钟读数分开。

自检示例：用 Python 的 float.fromhex 读取每个值，再用 fractions.Fraction 分别转换为精确分数后相减。按行、按列累加四个差值，每个和都应为零。作为量纲检查，将表中的最大压差除以 490 Pa，得到相对于参考压力的无量纲误差。

| 每直径格数 | 曲率加权 | 初始最大分数变化 | 原 / 扰动步数 | 扰动后三秒最大分数差 | 同 SI 最大压差 (Pa) | 跨单位最大压差 (Pa) |
|---:|---|---:|---:|---:|---:|---:|
| 8 | resolved | 5.5511e-17 | 767 / 767 | 2.88101e-08 | 2.439807e-06 | 2.079603e-06 |
| 16 | resolved | 5.5511e-17 | 3005 / 3005 | 8.75248e-07 | 0.0001125895 | 0.0001071213 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_balanced_phase_perturbation.py "$d/case2_scaled_viscous_unit_clocks.json" --cells 8 --curvature height_circular_resolved_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_balanced_phase_ulp_8_16.json
python scripts/verify_hysing_balanced_phase_perturbation.py "$d/case2_scaled_viscous_unit_clocks.json" --cells 16 --curvature height_circular_resolved_extension --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_balanced_phase_ulp_8_16.json
```

[逐格浮点数、时钟和场误差](artifacts/leg_hysing/case2_balanced_phase_ulp_8_16.json) · [独立单位制对照](artifacts/leg_hysing/case2_scaled_viscous_unit_clocks.json)
