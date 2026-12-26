# 两套单位各自将稳定步长减半后，压差、速度和气泡裙部如何变化？

采用 Hysing 工况二，每直径 8 格、Youngs 输运和 RT0 毛细力。SI 与换算单位从同一物理初态分别运行至 3 s；每条轨迹自行计算稳定步长，再乘以 1 或 0.5，最后一步截断到同一物理终点。换算选用长度 0.5 m、速度 0.7 m/s 和密度 1000 kg/m³。

对互补通量和双相直接积分分别比较两档步长。换算后的末态压力和相分数以相同单位运行时的零场差为参考。物理精度另以三个研究组的平均上升速度轨迹计算 RMS 误差，并与三个末态轮廓分别计算裙部对称面积差后取平均。

首先比较每种通量的上下两行，再比较同一步长比例的两种通量。两个时钟均由各自轨迹决定；即使步数相同，各步的实际物理时刻也可能相异。

| 输运 | 步长比例 | SI / 换算步数 | 最大压差 (Pa) | 最大相分数差 | 速度 RMS (mm/s) | 裙部误差 (cm²) |
|---|---:|---:|---:|---:|---:|---:|
| 互补通量 | 100% | 767 / 767 | 0.048691 | 0.000573847 | 16.415560 | 176.994384 |
| 互补通量 | 50% | 1534 / 1534 | 8.16316e-07 | 8.01185e-09 | 16.793126 | 179.040841 |
| 双相直接积分 | 100% | 767 / 767 | 0.545904 | 0.0015231 | 16.415560 | 176.994384 |
| 双相直接积分 | 50% | 1534 / 1534 | 1.98517e-07 | 4.57603e-09 | 16.793126 | 179.040843 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --complementary-split-flux --time-refinement 0 3 .5 --include-terminal-field --check-against "$d/case2_half_complementary_split_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_half_complementary_split_history_8.json" --check-against "$d/case2_half_complementary_split_score_8.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --complementary-split-flux --stable-step-fraction .5 --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_half_complementary_split_units_8.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_resolved_extension --direct-phase-flux --time-refinement 0 3 .5 --include-terminal-field --check-against "$d/case2_half_direct_phase_flux_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_half_direct_phase_flux_history_8.json" --check-against "$d/case2_half_direct_phase_flux_score_8.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --direct-phase-flux --stable-step-fraction .5 --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_half_direct_phase_flux_units_8.json"
```

[速度、裙部与单位核对](artifacts/leg_hysing/case2_independent_half_step_8.json) · [共同稳定步长对照](HYSING-JOINT-STABLE-CLOCK.md)
