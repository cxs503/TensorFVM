# 曲率的局部拟合坐标系按界面片段长度加权时，从每直径 24 格加密到 32 格，单位换算误差是否收敛？

固定 Youngs 输运和 RT0 毛细力，用界面片段长度加权确定局部拟合坐标系。从静止推进完整 Hysing 工况二水槽到 3 s。以三个研究组的平均速度轨迹为速度参照，并对三个独立末态轮廓分别计算裙部对称面积差，最后取平均。

将长度单位设为 0.5 m，速度单位为 0.7 m/s，密度单位为 1000 kg/m³。SI 和换算单位轨迹独立选择时间步，比较恢复到 SI 后的末态场。精确单位换算给出零差异。分别查看原始最大压差、面速度和相分数，避免将形状误差较小直接解释为单位一致性得到改善。

32 格末态在气体、液体及其余单元中分别占去均值压力平方误差的 0.736%、31.048%、68.216%。峰值单元中心为 (0.17969, 0.69531) m。

| 每直径格数 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 最大压差 (Pa) | 最大速度差 (m/s) | 最大相分数差 |
|---:|---:|---:|---:|---:|---:|
| 24 | 2.20037 | 44.88753 | 0.1284012 | 0.0006794783 | 0.0004821134 |
| 32 | 2.40377 | 35.79539 | 1.698139 | 0.002608791 | 0.003946055 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_weighted_frame_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_score_32.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 32 --duration 3 --model rt0_capillary --face-curvature height_circular_weighted_frame_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --pressure-regions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_units_32.json
```

[轨迹](artifacts/leg_hysing/case2_weighted_frame_history_32.json) · [外部评分](artifacts/leg_hysing/case2_weighted_frame_score_32.json) · [单位复算](artifacts/leg_hysing/case2_weighted_frame_units_32.json) · [加密对照](artifacts/leg_hysing/case2_weighted_frame_grid_comparison.json)
