# 在气泡参考轨迹的同一时刻读取槽壁压力载荷

Hysing 工况二采用 1 × 2 m 的封闭槽、直径 0.5 m 的气泡，每直径 8 格。气泡从静止上升，液气密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，重力加速度为 0.98 m/s²，界面张力为 1.96 N/m。使用 RT0 毛细力、已解析曲率供体、Youngs 输运和互补分裂通量。原生 SI 与长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的单位各运行一次。

在轨迹文件给出的共同观测时刻，从前后两个接受步的压力场线性插值，先换回 Pa，再积分四面流体作用于壁面的压力。力以 N/m 表示，每单位槽深关于槽中心的力矩以 N 表示，逆时针为正。整体增加常压力对闭合边界上的合力与总力矩没有影响。轨迹文件提供时间、形心和速度，壁面载荷的独立数值对照来自边界面上的高斯积分。

| 物理时间 (s) | SI 竖向合力 (N/m) | 换算后竖向合力 (N/m) | 两单位竖向合力差绝对值 (N/m) |
|---:|---:|---:|---:|
| 0.05 | -1648.3567611352 | -1648.3567611352 | 2.274e-13 |
| 0.1 | -1652.8609786167 | -1652.8609786167 | 1.819e-12 |

两次独立复算的输出逐字节相同。另行重放两套时钟，在每个边界面上用两个高斯点计算端点载荷，然后在物理时间上插值。通过命令行取得的结果与这一对照的最大差为 Fx 1.41e-13 N/m、Fy 4.55e-13 N/m、Mz 1.37e-13 N。空间与时间解析回归使用线性时间、双线性空间的压力场；镜面半槽回归检验偶对称反射后的整槽力矩。

[原始数据、独立积分与误差](artifacts/leg_hysing/case2_sampled_wall_pressure_loads_8.json) · [Hysing 等的原始工况](https://doi.org/10.1002/fld.1934)

## 命令行复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python -m tensorfvm.twophase_gap.hysing_rt0 "$d/featflow_trajectory_reference.json" --case 2 --cpd 8 --end .1 --wall-pressure-loads --formulation rt0_capillary --canonical-material-units --complementary-split-flux --face-curvature height_circular_resolved_extension
python scripts/verify_hysing_observed_wall_loads.py "$d/featflow_trajectory_reference.json" > /tmp/observed-wall-loads.json
diff -u "$d/case2_sampled_wall_pressure_loads_8.json" /tmp/observed-wall-loads.json
python -m pytest -q tests/test_tank_pressure_load.py tests/test_hysing_pressure_history.py tests/test_hysing_rt0_formulations.py
```

[比较竖向混合物动量与两个冲量](HYSING-TANK-VERTICAL-IMPULSE.md)
