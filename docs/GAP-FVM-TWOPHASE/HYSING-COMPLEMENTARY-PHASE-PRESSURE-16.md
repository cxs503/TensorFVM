# 每直径 16 格时，哪些相区贡献了 Hysing 跨单位压差？

Hysing 工况二取 1 × 2 m 封闭槽，直径 0.5 m 的气泡由静止上升至 3 s。液气密度 1000、1 kg/m³，动力黏度 10、0.1 Pa·s，重力 0.98 m/s²，张力 1.96 N/m。使用相同 Youngs 输运、互补通量、RT0 毛细力和已解析曲率供体。分别在 SI 及长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的单位下独立选择时间步。将末态压力统一转换为 Pa，按 SI 减换算取差，再减去空间均值。

两条轨迹的液相体积分数同时小于等于 10⁻⁶ 时记为气相，同时大于等于 1−10⁻⁶ 时记为液相，其余单元归入混合或相态不一致组。所有单元面积相等。

| 相区 | 单元数 | 压差 RMS (Pa) | 全域平方压差占比 |
|---|---:|---:|---:|
| 共同纯气 | 156 | 4.00118e-08 | 1.096% |
| 共同纯液 | 1794 | 9.82861e-08 | 76.035% |
| 混合或不一致 | 98 | 2.30624e-07 | 22.869% |

全域去均值 RMS 为 1.05495e-07 Pa，最大绝对去均值压差 1.35883e-06 Pa。气泡上升速度按换算减 SI 取差，为 -2.40243e-08 mm/s，其中速度场贡献 5.69417e-09 mm/s，气体权重贡献 -2.97184e-08 mm/s。速度分解使用对称乘积差恒等式，分别对两条轨迹的气体面积归一化。误差分布描述共同物理终点，无法单凭一个终点确定最初偏差的来源。

## 对照与复算

两种脚本独立推进至 3 s，末步步数与全部压力基准指标逐项重现。三组平方压差之和与全域单元数乘 RMS² 相符，速度分解余量小于 10⁻¹² m/s。用解析时变压力场检验采样器与壁面载荷积分。[压力与时间插值参考](HYSING-PRESSURE-SAMPLING.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --pressure-regions --rise-speed-budget --complementary-split-flux --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_phase_pressure_16.json
```

## 压差随时间的变化

两套单位分别按稳定时间步推进，在同一物理时刻取线性插值。壁面净力按每米槽深计。[完整观测与时钟](artifacts/leg_hysing/case2_complementary_pressure_history_16.json)

| 时刻 (s) | 最大去均值压差 (Pa) | 竖向壁面合力差 (N/m) |
|---:|---:|---:|
| 0.025 | 5.25178e-12 | -1.723066e-13 |
| 0.25 | 5.586786e-11 | -3.819167e-13 |
| 0.5 | 4.205152e-08 | 6.427605e-10 |
| 0.75 | 6.409083e-08 | 5.855352e-10 |
| 1 | 4.276778e-08 | 1.992683e-09 |
| 1.25 | 8.46214e-08 | 2.189076e-10 |
| 1.5 | 2.451914e-06 | 2.178312e-08 |
| 1.75 | 1.535227e-07 | -9.686836e-09 |
| 2 | 1.129435e-07 | 4.20827e-08 |
| 2.25 | 3.174901e-07 | -2.061189e-08 |
| 2.5 | 1.200329e-06 | -1.034516e-07 |
| 2.75 | 4.928306e-06 | -9.969416e-08 |
| 3 | 1.358827e-06 | 1.600261e-07 |

在仓库根目录导出上列环境变量后，执行以下命令可逐项核对时序。

```sh
python scripts/verify_hysing_wall_load_history.py --cells 16 --times .025 .25 .5 .75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 > /tmp/history16.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_pressure_history_16.json /tmp/history16.json
```

[三相区、上升速度与原始压力指标](artifacts/leg_hysing/case2_complementary_phase_pressure_16.json)

[用 240 个观测核对峰值与冲量](HYSING-DENSE-PRESSURE-SAMPLING-16.md)
