# 沿整条界面线段拟合曲率：Hysing 工况二，每直径 8 格

取局部切向坐标 t 和法向高度 z，以抛物线 z=a+bt+ct² 描述界面。两种方案都在接收单元线段中点评价斜率，并使用相同的高度函数、邻格曲率和局部坐标系。对仍需抛物线估计的单元，比较已有中点位置和切向残差拟合与整段平方残差积分。

设直线段上的均匀切向偏移为 δ，V=E[δ²]=L²cos²θ/12。单元线段贡献的 t² 均值是 t₀²+V。平方残差展开后，二次项正规方程还需加入 Var(δ²)=4V²/5。核对时用五点高斯积分分别在方格及两种长方格上采样直线段，直接求最小二乘解。

Hysing 工况二在 1 × 2 m 槽内由静止上升，初始直径 0.5 m，液气密度 1000/1 kg/m³、黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。Youngs 输运与 RT0 压力固定。速度 RMS 以 TP2D、FreeLIFE、MooNMD 三组参考平均速度为基准；3 s 裙部面积差采用 y<0.8125 m 的轮廓。单位回归用 SI 与气泡单位独立推进，末态压差去均值后取最大绝对值。

| 拟合 | 速度 RMS (mm/s) | 裙部面积差 (cm²) | 跨单位最大去均值压差 (Pa) |
|---|---:|---:|---:|
| 中点及切向 | 17.0695 | 171.59 | 6.709339e-06 |
| 整段积分 | 17.1589 | 171.96 | 1.073094e-07 |

用半轴 0.28/0.07 m 的解析椭圆检验受影响网格的弧长乘曲率，对照各格内解析切线转角。下表为四种亚格偏移的绝对转角误差之和；图形旋转与网格间距改变可用高度函数的区域。

| 网格 | 旋转角 | 改变的弧段单元数 | 中点误差 (rad) | 整段误差 (rad) |
|---|---:|---:|---:|---:|
| 32 | 0° | 36 | 4.37271 | 4.46314 |
| 32 | 31° | 25 | 2.42606 | 2.56071 |
| 64 | 0° | 4 | 0.1667 | 0.169297 |
| 64 | 31° | 8 | 0.256896 | 0.253835 |
| 128 | 0° | 0 | 0 | 0 |
| 128 | 31° | 5 | 0.0799096 | 0.0769906 |

两次独立复算的历史、评分和单位回归输出逐字节一致。以下命令从仓库根目录执行。

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_integrated_segment_extension --include-terminal-field --check-against "$d/case2_integrated_segment_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_integrated_segment_history_8.json" --check-against "$d/case2_integrated_segment_score_8.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_integrated_segment_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_integrated_segment_units_8.json"
python scripts/verify_facet_midpoint_offsets.py --integrate-segments --check-against "$d/integrated_segment_ellipse_offsets.json"
```

[完整轨迹](artifacts/leg_hysing/case2_integrated_segment_history_8.json) · [独立参考评分](artifacts/leg_hysing/case2_integrated_segment_score_8.json) · [单位回归](artifacts/leg_hysing/case2_integrated_segment_units_8.json)
