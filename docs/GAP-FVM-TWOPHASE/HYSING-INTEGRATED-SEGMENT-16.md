# 沿整条界面线段拟合曲率：Hysing 工况二，每直径 16 格

取局部切向坐标 t 和法向高度 z，以抛物线 z=a+bt+ct² 描述界面。两种方案都在接收单元线段中点评价斜率，并使用相同的高度函数、邻格曲率和局部坐标系。对仍需抛物线估计的单元，比较已有中点位置和切向残差拟合与整段平方残差积分。

设直线段上的均匀切向偏移为 δ，V=E[δ²]=L²cos²θ/12。单元线段贡献的 t² 均值是 t₀²+V。平方残差展开后，二次项正规方程还需加入 Var(δ²)=4V²/5。核对时用五点高斯积分分别在方格及两种长方格上采样直线段，直接求最小二乘解。

Hysing 工况二在 1 × 2 m 槽内由静止上升，初始直径 0.5 m，液气密度 1000/1 kg/m³、黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。Youngs 输运与 RT0 压力固定。速度 RMS 以 TP2D、FreeLIFE、MooNMD 三组参考平均速度为基准；3 s 裙部面积差采用 y<0.8125 m 的轮廓。单位回归用 SI 与气泡单位独立推进，末态压差去均值后取最大绝对值。

| 拟合 | 速度 RMS (mm/s) | 裙部面积差 (cm²) | 跨单位最大去均值压差 (Pa) |
|---|---:|---:|---:|
| 中点及切向 | 3.89871 | 59.3058 | 3.532871e-05 |
| 整段积分 | 3.9688 | 61.638 | 8.766147e-05 |

两次独立复算的历史、评分和单位回归输出逐字节一致。以下命令从仓库根目录执行。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_integrated_segment_extension --include-terminal-field --check-against "$d/case2_integrated_segment_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_integrated_segment_history_16.json" --check-against "$d/case2_integrated_segment_score_16.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_integrated_segment_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_integrated_segment_units_16.json"
python scripts/verify_facet_midpoint_offsets.py --integrate-segments --check-against "$d/integrated_segment_ellipse_offsets.json"
```

[完整轨迹](artifacts/leg_hysing/case2_integrated_segment_history_16.json) · [独立参考评分](artifacts/leg_hysing/case2_integrated_segment_score_16.json) · [单位回归](artifacts/leg_hysing/case2_integrated_segment_units_16.json)
