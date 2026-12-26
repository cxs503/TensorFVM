# 每直径 16 格时，保持纯相的通量更新能否改善工况二的速度、裙部和单位一致性？

取 Hysing 工况二的完整水槽，每直径 16 格，使用 RT0 毛细力、已解析的曲率供体、Youngs 输运。保持相同的物理参数，从静止推进到 3 s。对照组采用原分裂更新，试验组在液相占优的单元直接对气相面通量做差，不截断微量相。

三组独立研究的平均速度作为上升速度 RMS 的参考，末态裙部用模拟轮廓与三组轮廓各自的对称面积差再取均值。单位控制采用长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³，对比两条独立自适应轨迹在 3 s 的最大物理压差。

统计 0 < min(α,1−α) ≤ 10⁻¹² 的末态单元数，比较微量相变化是否同时改善独立速度和轮廓指标。表中压差包含压力基准偏移，另在单位回归中给出试验组去均值 RMS 与相邻单元压差。

| 更新 | 微量相单元数 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 两套单位末态最大压差 (Pa) |
|---|---:|---:|---:|---:|
| 原更新 | 原记录未保存相场 | 4.062000 | 54.849057 | 0.0001071213 |
| 互补通量 | 92 | 4.062000 | 54.849061 | 1.358827e-06 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_resolved_extension --complementary-split-flux --include-terminal-field --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_split_16_history.json
python scripts/compare_hysing_jump_consensus.py "$ref" docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_split_16_history.json --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_split_16_score.json
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --complementary-split-flux --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_split_16_units.json
```

[轨迹](artifacts/leg_hysing/case2_complementary_split_16_history.json) · [外部参考评分](artifacts/leg_hysing/case2_complementary_split_16_score.json) · [独立单位换算](artifacts/leg_hysing/case2_complementary_split_16_units.json) · [两种更新对照](artifacts/leg_hysing/case2_complementary_split_16_comparison.json)

## 四种网格下的同一工况

| 每直径格数 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 跨单位末态最大压差 (Pa) |
|---:|---:|---:|---:|
| 8 | 16.415560 | 176.994384 | 0.04869097 |
| 16 | 4.062000 | 54.849061 | 1.358827e-06 |
| 24 | 2.168696 | 56.981150 | 0.5230638 |
| 32 | 2.307702 | 37.989144 | 276.3254 |

从每直径 24 格细化至 32 格，计算裙部更接近参考轮廓，速度 RMS 却略微升高。两个物理量须分别对照参考。两套单位间的压力差还受离散轨迹的扰动增长影响。

[8 格原记录](HYSING-COMPLEMENTARY-SPLIT-8.md) · [24 格原记录](HYSING-COMPLEMENTARY-SPLIT-24.md) · [32 格原记录](HYSING-COMPLEMENTARY-SPLIT-32.md)

[速度、形心和圆度的共同参考范围](HYSING-COMPLEMENTARY-JOINT-OBSERVABLES.md)
