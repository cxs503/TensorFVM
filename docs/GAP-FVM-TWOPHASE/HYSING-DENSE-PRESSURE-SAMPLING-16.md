# 缩小观测间隔后，峰值压差和壁面力冲量改变多少？

Hysing 工况二，每直径 16 格，SI 与换算单位两条轨迹均从静止到 3 s。保持稳定时间步、互补通量、已解析曲率与 RT0 毛细力设置相同，单独加密压力观测。换算参考量为 0.5 m、0.7 m/s 和 1000 kg/m³。密集观测取每 0.0125 s 一次，共 240 个时刻；原有 13 个观测的时间权重、压力指标和合力差逐项重现。下表在共同覆盖的 0.025–3 s 内统计两种采样。

| 采样 | 首次观测到去均值最大压差 >1 μPa (s) | 最大观测压差 (Pa) | 该峰值时刻 (s) | 竖向壁面净力差积分 (N·s/m) |
|---|---:|---:|---:|---:|
| 原观测 | 1.50000 | 4.92831e-06 | 2.75000 | -2.15315e-08 |
| 密集观测 | 1.50000 | 6.10735e-06 | 2.36250 | 2.70047e-08 |

最大值针对空间去均值后的压差场。冲量用带符号的壁面净力差按时间做梯形积分，负值表示在该时段内 SI 轨迹的竖向冲量较小。加密改变了时间取样误差，密集采样结果仍受求解时间步与插值精度限制。

## 独立对照与复算

首先核对两次输出逐字节相同，再将全部共同观测同原 13 点轨迹逐项比较。线性时间场与二次时间场的独立回归分别验证时间单位与插值误差。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python - <<'PYCODE'
import json
from pathlib import Path
from scripts.verify_hysing_wall_load_history import measure
actual = measure(16,[i/80 for i in range(1,241)])
saved = json.loads(Path("docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_dense_pressure_history_16.json").read_text())
assert actual == saved
PYCODE
python -m pytest -q tests/test_hysing_pressure_history.py tests/test_tank_pressure_load.py
```

[240 个时刻与压力误差](artifacts/leg_hysing/case2_complementary_dense_pressure_history_16.json) · [原有 13 个时刻](HYSING-COMPLEMENTARY-PHASE-PRESSURE-16.md)

[用解析壁面力验证时间冲量积分](TANK-WALL-IMPULSE-CLOCK.md)

[按所有接受时间步核对冲量](HYSING-ACCEPTED-WALL-IMPULSE-16.md)

[逐壁核对压力力与中心力矩](HYSING-INDIVIDUAL-WALL-LOADS-16.md)
