# 静止圆泡的气液平均压力跳跃接近时，每个单元的压力也一致吗？

保持前一节的二维 Hysing 工况二材料、长度加权曲率、24 和 32 格网格以及两种圆心位置。关闭重力，两套单位各自推进 40 个 0.000125 s 的固定物理步长。二维圆的解析压力跳跃是 7.84 Pa，精确单位变换给出的同位置压力差为零。

在第 1、8、40 步保存 SI 和换算单位的完整压力与相分数。逐单元相减后报告原始空间最大值、去全域均值后的最大值和 RMS，并按两条轨迹是否都为纯气、纯液或处于界面附近统计平方误差。核对 12 对场的物理时刻与之前归档的气液平均跳跃。

将本表的逐单元原始最大压差与长度加权的 3 s 上升气泡指标比较，二者使用同一网格、单位和空间范数。前者是短时静止控制，后者包含重力、界面形变和独立自适应时间步，两组数据不能单独确定动态分歧的成因。

| 每直径格数 | 圆心偏移 (格) | 第 40 步原始最大差 (Pa) | 去均值最大差 (Pa) | RMS (Pa) | 最大相分数差 |
|---:|---|---:|---:|---:|---:|
| 24 | [0.0, 0.0] | 6.55032e-15 | 6.53942e-15 | 2.3637e-15 | 2.22045e-16 |
| 24 | [0.5, 0.5] | 4.77396e-15 | 4.79814e-15 | 1.06783e-15 | 0 |
| 32 | [0.0, 0.0] | 7.10543e-15 | 7.02928e-15 | 8.75613e-16 | 0 |
| 32 | [0.5, 0.5] | 1.06581e-14 | 1.06562e-14 | 1.04885e-15 | 0 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_static_pressure_unit_fields.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_length_static_units_24_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_length_static_pressure_fields.json
```

[完整场的压力差和分相预算](artifacts/leg_hysing/case2_length_static_pressure_fields.json) · [静止圆泡平均跳跃](HYSING-LENGTH-STATIC-UNITS-24-32.md) · [上升气泡的压力场与外部轮廓对照](HYSING-FACET-LENGTH-GRID-32.md)
