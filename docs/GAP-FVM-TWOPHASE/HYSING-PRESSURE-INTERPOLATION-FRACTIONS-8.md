# 2.35 s 的气泡压差峰值来自压力快照还是观测时间权重？

Hysing 工况二，每直径 8 格，互补通量和已解析曲率供体，从静止独立推进到 3 s。原生 SI 时钟与换算时钟（0.5 m、0.7 m/s、1000 kg/m³）一般在不同时间接受压力场。同一物理时刻的插值压力差既包含两对端点压力的差，也受两个右端权重 w、z 之差影响。

记 S₀、S₁ 和 C₀、C₁ 为换回 Pa 的两对压力场，取 h=(w+z)/2。端点贡献为 (1−h)(S₀−C₀)+h(S₁−C₁)，权重贡献为 (w−z)[(S₁−S₀)+(C₁−C₀)]/2。两者逐格相加恢复总压差。分别去掉各自的空间均值，再计算与总压差的协方差占总方差的份额。负值表示抵消；用两项 RMS 的和代替协方差会丢失方向信息。表中同时列出两个时钟的右端步号，以便解释端点配对。

| t (s) | SI / 换算右端步号 | 去均值最大压差 (Pa) | 端点份额 | 时间权重份额 |
|---:|---:|---:|---:|---:|
| 2.325 | 597 / 597 | 0.000869468 | 35.581% | 64.419% |
| 2.3375 | 600 / 600 | 0.00151588 | 63.157% | 36.843% |
| 2.35 | 603 / 603 | 4.98762 | 100.01% | -0.012986% |
| 2.3625 | 606 / 606 | 0.0752047 | 100.52% | -0.5231% |
| 2.375 | 609 / 609 | 0.0752622 | 98.353% | 1.6465% |
| 2.75 | 704 / 704 | 0.076618 | 99.884% | 0.11613% |
| 3 | 767 / 767 | 0.048691 | 100% | 0% |

每个观测的原始压差、壁面力差以及两个时钟的端点和权重均与独立密集采样逐项一致。该分解描述同一物理时刻怎样由两对快照重建压差，无法单独确定哪一个早期求解步骤首先产生状态偏差。

## 复算

合成升压场分别只改变端点、只改变时间权重及保持两者相同，检验分解归属与零方差情形。两次完整运行逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_wall_load_history.py --cells 8 --times 2.325 2.3375 2.35 2.3625 2.375 2.75 3 --decompose >/tmp/fractions.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_pressure_interpolation_fractions_8.json /tmp/fractions.json
python -m pytest -q tests/test_hysing_pressure_history.py tests/test_tank_pressure_load.py
```

[端点与时间权重的逐项误差](artifacts/leg_hysing/case2_pressure_interpolation_fractions_8.json) · [240 点采样对照](HYSING-DENSE-PRESSURE-SAMPLING-8.md)
