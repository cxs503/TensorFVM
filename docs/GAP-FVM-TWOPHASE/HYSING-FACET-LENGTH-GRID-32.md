# 曲率按界面长度加权时，从每直径 24 格加密到 32 格，单位换算误差是否收敛？

固定 Youngs 输运和 RT0 毛细力，以界面片段长度给曲率供体加权。从静止推进完整 Hysing 工况二水槽到 3 s。以三个研究组的平均速度轨迹为速度参照，并对三个独立末态轮廓分别计算裙部对称面积差，最后取平均。

将长度单位设为 0.5 m，速度单位为 0.7 m/s，密度单位为 1000 kg/m³。SI 和换算单位轨迹独立选择时间步，比较恢复到 SI 后的末态场。精确单位换算给出零差异。分别查看原始最大压差、面速度和相分数，避免将形状误差较小直接解释为单位一致性得到改善。

| 每直径格数 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 最大压差 (Pa) | 最大速度差 (m/s) | 最大相分数差 |
|---:|---:|---:|---:|---:|---:|
| 24 | 2.25477 | 59.23241 | 0.02372127 | 1.785896e-05 | 4.482536e-05 |
| 32 | 2.31327 | 37.61764 | 126.181 | 0.2891665 | 0.1697577 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_length_extension --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_history_32.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_history_32.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_score_32.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 32 --duration 3 --model rt0_capillary --face-curvature height_circular_length_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_curvature_length_units_32.json
```

[轨迹](artifacts/leg_hysing/case2_curvature_length_history_32.json) · [外部评分](artifacts/leg_hysing/case2_curvature_length_score_32.json) · [单位复算](artifacts/leg_hysing/case2_curvature_length_units_32.json) · [加密对照](artifacts/leg_hysing/case2_curvature_length_grid_comparison.json)
