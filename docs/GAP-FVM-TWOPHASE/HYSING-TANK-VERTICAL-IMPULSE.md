# 槽壁压力与重力的冲量怎样对应气液混合物的竖向动量？

Hysing 工况二，1 × 2 m 水槽，初始直径 0.5 m，液气密度 1000 与 1 kg/m³，动力黏度 10 与 0.1 Pa·s，重力加速度 0.98 m/s²，界面张力 1.96 N/m。采用 RT0 毛细力、已解析曲率供体、互补分裂通量和 Youngs 重构；分别在 SI 和以 0.5 m、0.7 m/s、1000 kg/m³ 为基准的单位下运行。每直径 8、16、32 格，各自推进到 0.025、0.05 和 0.1 s，在三个物理时刻截断时间步。

用单元液相分数取得混合密度，用上下 MAC 面的算术平均取得单元竖向速度。对两者乘积作面积积分得到每米槽深动量。竖直向上为正。流体受壁面压力的合力与流体施加在壁面上的合力符号相反，因此以 −Fy 积分得到流体的压力冲量。重力项为 −gM。每个接受步使用右端载荷乘以实际物理步长。

| 每直径格数 | SI 动量变化 | 压力冲量 | 重力冲量 | 剩余项 | 两套单位剩余项之差的绝对值 |
|---:|---:|---:|---:|---:|---:|
| 8 | -11.92827 | 164.849 | -176.777 | -0.0002468832 | 0 |
| 16 | -11.8918 | 164.8967 | -176.777 | -0.01148947 | 2.842e-14 |
| 32 | -11.83625 | 164.9537 | -176.777 | -0.01294871 | 2.274e-13 |

表列 0.1 s 的累计量，单位均为 N·s/m。剩余项定义为动量变化减压力冲量再减重力冲量。该数值同时受其他离散力、单元质量与速度重构、时间积分和压力边界外推影响，单凭它无法识别某一种力的误差。两层分片静水的解析回归给出单位槽深质量 20 kg/m 与竖向壁面合力 −60 N/m；线性面速度给出 14 N·s/m 的精确重构动量。

独立复核将相邻单元各半质量分给共享面，再在面上求动量，并对每个壁面使用双点高斯积分。六组轨迹所有接受步中的最大差为动量 3.55e-15 N·s/m、壁面合力 2.96e-12 N/m。两次复算的三网格记录逐字节相同。

## 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_hysing_vertical_impulse.py --cells 8 16 32 >/tmp/impulse.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_tank_vertical_impulse.json /tmp/impulse.json
python -m pytest -q tests/test_tank_pressure_load.py tests/test_hysing_pressure_history.py tests/test_hysing_rt0_formulations.py
```

[六组轨迹与独立误差](artifacts/leg_hysing/case2_tank_vertical_impulse.json) · [轨迹观测时刻的壁面合力](HYSING-OBSERVED-WALL-LOADS.md)

[用内面质量和压差重算剩余项](HYSING-MAC-INTERIOR-VERTICAL-IMPULSE.md)
