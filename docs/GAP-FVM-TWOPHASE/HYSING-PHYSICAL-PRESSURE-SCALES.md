# 解释 Hysing 的压力误差时，用惯性压强、液柱压头还是毛细跳跃？

两个工况均取水槽高度 H = 2 m、初始圆泡直径 D = 0.5 m、液相密度 ρₗ = 1000 kg/m³ 和重力加速度 g = 0.98 m/s²。工况一的气相密度为 100 kg/m³，表面张力为 24.5 N/m；工况二相应为 1 kg/m³ 和 1.96 N/m。材料与几何参考来自 Hysing 等（2009）表 I 及工况图，DOI 10.1002/fld.1934。

选择参考量时先确定需要解释的机制。液相惯性压强为 ρₗgD，全槽纯液体的静水压差为 ρₗgH，跨一个直径的浮力压强为 (ρₗ−ρg)gD，初始二维静止圆泡的毛细跳跃为 2σ/D。全液柱压差是对照尺度；计算气液混合槽的实际压差需要当地密度场。

使用 --pressure-scales 输出按实际材料与网格高度恢复到 Pa 的四个值。每个工况分别用 SI、气泡单位和第三组自定义单位推进至 0.01 s，再对照独立 SI 手算值。举例而言，工况二的 126.181 Pa 约为惯性压强的 25.75%，也约为初始毛细跳跃的 16.09 倍。这些比值用来说明量级，不能视作外部压力观测误差。

关闭重力时液柱、浮力和重力惯性压强均为零；关闭表面张力时实际驱动力对应的毛细跳跃为零。对于无重力或表面张力系数为零的对照，标准相似量报告分别用 null 表示无定义的重力时间或 Eötvös 数。

| 工况 | 单位基值 (m, m/s, kg/m³) | 惯性压强 (Pa) | 全液柱压差 (Pa) | 浮力压强 (Pa) | 毛细跳跃 (Pa) | 最大相对误差 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [1.0, 1.0, 1.0] | 490 | 1960 | 441 | 98 | 0 |
| 1 | [0.5, 0.7, 1000.0] | 490 | 1960 | 441 | 98 | 2.22e-16 |
| 1 | [0.37, 0.43, 823.0] | 490 | 1960 | 441 | 98 | 2.22e-16 |
| 2 | [1.0, 1.0, 1.0] | 490 | 1960 | 489.51 | 7.84 | 0 |
| 2 | [0.5, 0.7, 1000.0] | 490 | 1960 | 489.51 | 7.84 | 2.22e-16 |
| 2 | [0.37, 0.43, 823.0] | 490 | 1960 | 489.51 | 7.84 | 2.22e-16 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_trajectory_reference.json
tensorfvm-hysing-rt0 "$ref" --case 2 --cpd 8 --end .01 --formulation rt0_capillary --canonical-material-units --length-unit .37 --velocity-unit .43 --density-unit 823 --pressure-scales --reference-quantities
python scripts/verify_hysing_reference_quantities.py "$ref" --pressure-scales --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_physical_pressure_scales.json
python -m pytest -q tests/test_hysing_unit_scales.py
```

[六组单位配置的实际输出](artifacts/leg_hysing/hysing_physical_pressure_scales.json) · [两个网格的动态压力误差](HYSING-FACET-LENGTH-GRID-32.md) · [相似数与单位换算](HYSING-DIMENSIONAL-REFERENCE-REPORT.md)
