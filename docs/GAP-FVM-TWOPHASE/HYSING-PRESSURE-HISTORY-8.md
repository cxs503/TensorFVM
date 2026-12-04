# Hysing 工况二的跨单位压差在何时增大？

在每直径 8 格的 1 × 2 m 水槽中，让直径 0.5 m 的气泡从静止上升至 3 s。计算使用 Youngs 输运、互补通量、RT0 毛细力和已解析曲率供体。比较 SI 与长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的换算轨迹。两条轨迹各自选择稳定步并在相同物理时刻插值得到压力，以 SI 减换算求差。观察间隔 0.25 s，并额外记录 0.025 s。

| 时刻 (s) | 最大去均值压差 (Pa) | 竖向壁面净力差 (N/m) |
|---:|---:|---:|
| 0.025 | 6.56275e-13 | -3.55271e-15 |
| 0.25 | 5.30699e-10 | 1.66985e-10 |
| 0.5 | 4.63393e-09 | -1.31619e-09 |
| 0.75 | 1.06059e-05 | 1.3621e-06 |
| 1 | 0.00193988 | -0.00020084 |
| 1.25 | 0.000793336 | 0.000174571 |
| 1.5 | 0.000435947 | -0.000100286 |
| 1.75 | 0.000323146 | 0.000162029 |
| 2 | 0.000621909 | 1.7627e-05 |
| 2.25 | 0.000762663 | -0.000413171 |
| 2.5 | 0.0417832 | -0.0127769 |
| 2.75 | 0.076618 | -0.00164204 |
| 3 | 0.048691 | 0.00729197 |

最大去均值压差在 2.25 s 为 0.000763 Pa，2.5 s 为 0.0418 Pa，2.75 s 为 0.0766 Pa，3 s 为 0.0487 Pa。13 个观测中首次超过 0.01 Pa 的时刻为 2.5 s。该采样间隔无法定位第一次连续越阈的精确时刻，轨迹也未单调增长。局部压差与竖向净力差的峰值出现在不同的观测时刻。

## 独立对照与复算

终点重现此前独立的互补通量运行，逐项核对接受步数、压力偏置、RMS、最大值及相邻压力跳量。内部时刻使用经线性和二次解析时间场检验的插值。两次完整运行结果相同。[压力采样与解析检验](HYSING-PRESSURE-SAMPLING.md) · [独立终点记录](artifacts/leg_hysing/case2_complementary_split_8_units.json)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_wall_load_history.py --cells 8 --times .025 .25 .5 .75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 > /tmp/pressure-history.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_pressure_history_8.json /tmp/pressure-history.json
python -m pytest -q tests/test_hysing_pressure_history.py tests/test_tank_pressure_load.py
```

[13 个时刻的原始压力指标与时钟](artifacts/leg_hysing/case2_complementary_pressure_history_8.json)

[用 240 个观测核对峰值与冲量](HYSING-DENSE-PRESSURE-SAMPLING-8.md)
