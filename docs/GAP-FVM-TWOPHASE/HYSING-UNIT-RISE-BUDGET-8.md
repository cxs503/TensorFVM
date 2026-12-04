# Hysing 工况二单位换算与气泡平均上升速度（每直径 8 格）

工况二为 1 × 2 m 槽内的静止气泡，初始中心 (0.5, 0.5) m、直径 0.5 m，每直径 8 格。液气密度 1000/1 kg/m³，动力黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。上下无滑移、两侧自由滑移。两次积分从同一物理初态出发，各自选步。第二套单位的长度、速度和密度基准分别为 0.5 m、0.7 m/s 和 1000 kg/m³。

## 速度差的计算

在均匀网格取相邻两个竖直速度面的算术平均得到单元中心速度 v，把每格气相面积除以总气相面积得到权重 w。以 A 表示 SI，B 表示换算回 SI 的第二次计算。两个端点的气泡速度由现有 bubble_metrics 分别测量。拆分总差 U_B − U_A 的两项为 Σ[(w_A+w_B)/2](v_B−v_A) 和 Σ[(v_A+v_B)/2](w_B−w_A)。本案例选用单元中心观测量，亚单元速度积分会改变观测量。闭合余差记录浮点运算的影响。

| t (s) | 接受步数 SI/换算 | SI 上升速度 (m/s) | 总差 (m/s) | 速度场项 (m/s) | 气相权重项 (m/s) | 闭合余差 (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 33/33 | 0.089474047 | 1.11022e-16 | 6.59081e-17 | 1.13894e-18 | 4.398e-17 |
| 3 | 768/768 | 0.198846534 | 3.20361e-11 | 1.55907e-11 | 1.64454e-11 | -3.488e-19 |

## 与公开物理量对照

按物理时刻对源表第 5 列分段线性插值。此处的绝对速度对照独立于两套单位的自洽性检查。

| t (s) | 参考 | 上升速度 (m/s) | SI 计算减参考 (mm/s) |
|---:|---|---:|---:|
| 0.15 | TP2D | 0.088202600 | +1.27145 |
| 0.15 | FreeLIFE | 0.086871400 | +2.60265 |
| 0.15 | MooNMD | 0.087619588 | +1.85446 |
| 3 | TP2D | 0.216815000 | -17.96847 |
| 3 | FreeLIFE | 0.205355650 | -6.50912 |
| 3 | MooNMD | 0.213172457 | -14.32592 |

[三组 FeatFlow 参考表（固定版本）](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2/quantities)

- c2g1l8.txt `7d16fe0a1ac91e90bf564f6a709f40bb80c9ee7550df85453551216a7363db6b`
- c2g2l3.txt `e24fe39ce44f4eeb709f1c0b84481604fa97f24030a256ad653b5dd6f5a7283b`
- c2g3l4.txt `3d840a5406bd3362bff608812adb775a2c33fba0e721a490e1d9d5cb97c56d1f`

## 回归复算

从仓库根目录执行。去掉新增的预算字段以后，3 秒输出的原有字段与既有归档完全相同。同一工况的两次完整计算输出逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for t in 0.15 3; do
  python scripts/verify_rt0_independent_clocks.py --cells 8 --duration "$t" --model rt0_capillary --density-unit 1000 --length-unit .5 --velocity-unit .7 --canonical-material-units --face-curvature height_circular_weighted_frame_extension --pressure-gauge --rise-speed-budget --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_unit_rise_budget_8.json
done
python -m pytest -q tests/test_hysing_rise_speed_budget.py tests/test_hysing_unit_scales.py
```

[逐项数值归档](artifacts/leg_hysing/case2_unit_rise_budget_8.json)
