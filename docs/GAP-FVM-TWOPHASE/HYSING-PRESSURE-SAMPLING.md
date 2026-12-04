# 怎样在同一物理时刻比较两条自适应压力轨迹？

两条轨迹分别在 SI 和换算单位下推进。给定一个观察时刻，只取包围该时刻的两个已接受压力场，按物理时间作线性插值，再计算压力差、空间均值、梯度和壁面净力。每条轨迹独立确定自己的稳定时间步，只有最后一步缩短至终点。归档保留两套时钟各自的左右时刻和插值权重。插值使用计算状态中随已接受时间步保存的压力。

采用 Hysing 工况二的 1 × 2 m 水槽、初始直径 0.5 m 的气泡和互补通量。换算单位为 0.5 m、0.7 m/s 和 1000 kg/m³；纵向合力为压力对水槽的作用力，按单位深度计。观察时刻取 0.00625、0.0125、0.01875、0.025 s，前三个为内部观测，最后一个为物理终点。

| 每直径格数 | SI / 换算步数 | 四个观测中最大去均值压差 (Pa) | 四个观测中最大竖向力差绝对值 (N/m) |
|---:|---:|---:|---:|
| 8 | 6 / 6 | 2.49594e-12 | 1.44595e-12 |
| 16 | 22 / 22 | 2.28602e-11 | 2.58815e-12 |
| 32 | 90 / 90 | 3.18207e-10 | 5.1517e-11 |

在三张网格上，末态步数、全部压力指标和壁面载荷差均逐项复现只要求终点输出的独立运行。表中最大值取自四个观察时刻；两个观测之间仍可能存在更大的瞬时差。

## 独立参考与复算

线性升压的解析场用于检验单位恢复、同一时间步内的多个观测及自然步序。对 p=t²，线性插值与真实值之差为 (t−t₀)(t₁−t)，可独立检查内部采样偏差。两次动态计算的输出逐字节相同。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 8 16 32; do
  python scripts/verify_hysing_wall_load_history.py --cells "$n" --times .00625 .0125 .01875 .025 > "/tmp/hysing-track-$n.json"
done
python - <<'PYCODE'
import json
from pathlib import Path
data = json.loads(Path("docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_sampled_pressure_startup.json").read_text())
assert data == [json.loads(Path(f"/tmp/hysing-track-{n}.json").read_text()) for n in (8, 16, 32)]
PYCODE
python -m pytest -q tests/test_hysing_pressure_history.py tests/test_tank_pressure_load.py
```

[各个观察时刻的指标与权重](artifacts/leg_hysing/hysing_sampled_pressure_startup.json) · [独立的终点压力与载荷](HYSING-TANK-WALL-PRESSURE.md)

[每直径 8 格的完整 3 s 压力时序](HYSING-PRESSURE-HISTORY-8.md)

[在同一物理终点分相区复算压差](HYSING-COMPLEMENTARY-PHASE-PRESSURE-16.md)
