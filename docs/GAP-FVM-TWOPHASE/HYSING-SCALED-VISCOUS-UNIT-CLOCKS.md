# 放宽黏性时间步后，气泡在两套单位下能否得到相同的压力场？

采用 Hysing 工况二的完整水槽与标准材料。对每直径 8、16 格、0.1 和 3 秒两个终点，各以 SI 和气泡单位独立确定稳定步长。气泡单位的长度、速度、密度基值分别为 0.5 m、0.7 m/s、1000 kg/m³。两套方程使用同一份 SI 材料表、RT0 毛细力算子、Youngs 界面重构和圆弧曲率延拓。

在每组配置中比较原始步长和四次正对角缩放的步长。将换算单位的压力乘以 490 Pa 转回 SI，逐格求差，再减去全场平均压力差。不可压缩封闭域的压力含任意常数，这一步保留的是空间起伏的差异。归档还给出逐面最大速度差、体积分数差、相邻压力跳跃差与气相、液相和混合区的误差平方和。

练习：先在相同网格与终点查看两套单位的接受步数，再比较去均值后的最大压差。步数一致并不保证中间时刻或压力场相同。外部速度及独立几何对照见三秒轨迹案例。

| 终点 (s) | 每直径格数 | 迭代数 | SI / 气泡单位步数 | 最大同序时刻差 (s) | 去均值压差 RMS (Pa) | 去均值最大压差 (Pa) | 最大速度差 (m/s) |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0.1 | 8 | 0 | 22 / 22 | 1.38778e-17 | 3.8438e-12 | 1.4323e-11 | 5.21718e-16 |
| 0.1 | 8 | 4 | 21 / 21 | 1.38778e-17 | 2.20277e-12 | 5.52083e-12 | 6.83481e-16 |
| 0.1 | 16 | 0 | 91 / 91 | 4.16334e-17 | 1.31011e-11 | 5.58467e-11 | 4.82947e-14 |
| 0.1 | 16 | 4 | 83 / 83 | 6.93889e-17 | 1.03694e-11 | 4.86344e-11 | 3.747e-14 |
| 3.0 | 8 | 0 | 767 / 767 | 1.70586e-09 | 2.36214e-07 | 2.0796e-06 | 2.06573e-08 |
| 3.0 | 8 | 4 | 665 / 665 | 3.83869e-09 | 3.00569e-06 | 2.15669e-05 | 9.22228e-08 |
| 3.0 | 16 | 0 | 3005 / 3005 | 6.66742e-09 | 1.00184e-05 | 0.000107121 | 5.19834e-07 |
| 3.0 | 16 | 4 | 2599 / 2599 | 8.86025e-11 | 2.09079e-06 | 2.86006e-05 | 9.87469e-08 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for t in 0.1 3; do for n in 8 16; do for count in 0 4; do python scripts/verify_rt0_independent_clocks.py --case 2 --cells "$n" --duration "$t" --length-unit .5 --velocity-unit .7 --density-unit 1000 --model rt0_capillary --canonical-material-units --face-curvature height_circular_resolved_extension --pressure-gauge --pressure-regions --viscous-bound-iterations "$count" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_scaled_viscous_unit_clocks.json; done; done; done
```

[八组配对复算及分区域压力残差](artifacts/leg_hysing/case2_scaled_viscous_unit_clocks.json) · [步长上限及独立速度参考](HYSING-SCALED-VISCOUS-BOUND.md)
