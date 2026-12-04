# 24 格加权曲率坐标系在独立时钟中减半步长，对速度、裙部和压力各有什么影响？

固定 Hysing 工况二、每直径 24 格、Youngs 输运和加权局部坐标系曲率，从静止推进至 3 s。两套单位分别根据自己的速度和物性估算稳定步长，按该步长的 100% 和 50% 计算，并在相同物理终点停止。

上升速度以三组独立参考曲线的平均值计算 RMS 差。裙部以三个末态轮廓各自的对称面积差求平均。单位一致性使用长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³，报告恢复到 SI 的两个末态场的空间最大差。

24 格半步末态在气体、液体及其余单元中分别占去均值压力平方误差的 4.058%、75.157%、20.786%。峰值单元中心为 (0.21875, 0.96875) m。

| 步长比例 | SI / 换算步数 | 速度 RMS (mm/s) | 裙部对称面积差 (cm²) | 末态最大压差 (Pa) | 面速度差 (m/s) | 相分数差 |
|---:|---|---:|---:|---:|---:|---:|
| 100% | 6698 / 6698 | 2.20037 | 44.88753 | 0.1284012 | 0.0006794783 | 0.0004821134 |
| 50% | 13393 / 13393 | 2.20725 | 54.99972 | 0.03602457 | 0.0006041143 | 0.0003464237 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 24 --model rt0_capillary --face-curvature height_circular_weighted_frame_extension --time-refinement 0 3 .5 --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_half_history_24.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_half_history_24.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_half_score_24.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --face-curvature height_circular_weighted_frame_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --stable-step-fraction .5 --pressure-gauge --pressure-regions --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_half_units_24.json
```

[轨迹](artifacts/leg_hysing/case2_weighted_frame_half_history_24.json) · [外部评分](artifacts/leg_hysing/case2_weighted_frame_half_score_24.json) · [单位复算](artifacts/leg_hysing/case2_weighted_frame_half_units_24.json) · [加密对照](artifacts/leg_hysing/case2_weighted_frame_half_comparison_24.json)
