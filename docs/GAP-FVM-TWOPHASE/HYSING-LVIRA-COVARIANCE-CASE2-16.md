# 加密到每直径 16 格后，修正的绝对残差 LVIRA 能复现哪些物理量？

Hysing 工况二，每直径 8 和 16 格，宽 1 m、高 2 m 槽内初始直径 0.5 m 的气泡从静止上升至 3 s。固定已解析供体曲率和 RT0 毛细力，两种网格均采用修正后的绝对残差 LVIRA。独立参考为 TP2D、FreeLIFE、MooNMD 的上升速度与终态裙部。另把长度、速度和密度单位改为 0.5 m、0.7 m/s、1000 kg/m³，再独立推进到相同的物理终点。

```text
相同初态 ┬→ 8 格求解 → SI 与换算单位各自推进
     └→ 16 格求解 → SI 与换算单位各自推进
           各自核对公开物理参考，并在共同终点比较场
```

速度误差取对三组均值的 RMS。裙部为 y<0.8125 m 的区域，报告对称差面积的三组均值。压力先换回 Pa 再去空间均值。两种网格均保留重复计算。

| 网格 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 最大分数差 | 去均值最大压差 (Pa) |
|---|---:|---:|---:|---:|
| 8 格 | 12.949444 | 191.030726 | 3.9054873e-07 | 3.5622986e-05 |
| 16 格 | 4.499738 | 71.121267 | 0.016838018 | 7.4482421 |

界面法向的几何一致性、流动对外部参考的偏差与单位回归分别计量。此处只比较两个网格；仍需独立加密数据来估计收敛率。

## 复算

```bash
git checkout 763243fcc4acfb320cb4acc644fc8db1f24dc8e3
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
args=(--case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira_l1)
python scripts/verify_hysing_bounded_shape.py "$ref" "${args[@]}" --include-terminal-field >/tmp/history.json
python scripts/compare_hysing_jump_consensus.py "$ref" /tmp/history.json >/tmp/score.json
python scripts/verify_rt0_independent_clocks.py "${args[@]}" --duration 3 --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge >/tmp/units.json
```

[量化误差与运行条件](artifacts/leg_hysing/case2_lvira_covariance_case2_16.json) · [初版完整气泡轨迹](HYSING-LVIRA-ABSOLUTE-CASE2-8.md)

[修正后的完整 SI 轨迹](artifacts/leg_hysing/case2_lvira_covariance_history_16.json)

[每直径 16 格时，让两套单位走同一个物理时间步会怎样？](HYSING-LVIRA-COMMON-CLOCK-16.md)

[形心首次到达四个指定高度时的时间和速度](HYSING-CENTROID-FIRST-PASSAGE.md)

[把稳定步长估算换到 SI，能否减少每直径 16 格的气泡单位偏差？](HYSING-LVIRA-SI-STEP-ESTIMATOR-16.md)

[向下取整稳定步长，每直径 16 格的两套单位能否独立复现气泡轨迹？](HYSING-PHYSICAL-STEP-BINS-16.md)
