# Hysing 工况二：单元内曲率的投影平均，每直径 16 格

1 × 2 m 水槽中，直径 0.5 m 的气泡从 (0.5, 0.5) m 静止上升。液气密度为 1000/1 kg/m³，动力黏度为 10/0.1 Pa·s，重力为 0.98 m/s²，表面张力为 1.96 N/m。两种计算均采用相同的 Youngs 输运、RT0 压力与整段最小二乘抛物线。无高度函数或邻格曲率可用的单元才使用拟合估计。

设拟合抛物线的两端斜率为 p₋、p₊，令 F(p)=p/√(1+p²)。以切向投影坐标 t 对有符号曲率积分，区间平均为 −z″[F(p₊)−F(p₋)]/(p₊−p₋)。坐标按网格间距缩放时还须除以物理尺度。代码令 p=sinh(s) 计算连续的差商，避免两端斜率相近时相减丢失精度。解析检验用独立 24 点高斯积分对方格和两种矩形格求平均。

| 投影区间取值 | 0.01–3 s 速度对三组均值 RMS (mm/s) | 裙部平均对称差 (cm²) | 跨单位最大去均值压差 (Pa) |
|---|---:|---:|---:|
| 中点 | 3.968803 | 61.637989 | 8.766147e-05 |
| 投影平均 | 3.968105 | 60.357293 | 1.96805e-06 |

速度参考来自 TP2D、FreeLIFE、MooNMD。裙部按 t=3 s 时 y<0.8125 m 的轮廓积分。压差来自 SI 与长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 单位下的独立轨迹。三项指标分别评价速度、几何和单位一致性。投影平均的两套单位在 3 s 的最大液相分数差为 2.1853e-08，最大速度分量差为 1.24317e-08 m/s。相同物理输入下应得到相同轨迹，实测差异仍需结合网格细化检查。

### 椭圆上的局部检验

半轴 0.28 m 和 0.07 m 的椭圆采用四种亚格位置，用单元内解析切线转角核对曲率乘弧长。下表为四种位置中两法给出不同曲率的弧段绝对误差之和。

| 单方向格数 | 转角 | 受影响弧段数 | 中点误差 (rad) | 投影平均误差 (rad) |
|---:|---:|---:|---:|---:|
| 32 | 0° | 36 | 4.46314 | 4.57957 |
| 32 | 31° | 25 | 2.56071 | 3.25868 |
| 64 | 0° | 4 | 0.169297 | 0.160171 |
| 64 | 31° | 8 | 0.253835 | 0.321108 |
| 128 | 0° | 0 | 0 | 0 |
| 128 | 31° | 5 | 0.0769906 | 0.0658279 |

两次从静止状态推进的轨迹、参考评分、单位对照和椭圆计算均逐字节相同。

[完整轨迹及参考摘要](artifacts/leg_hysing/case2_projected_average_history_16.json) · [独立评分](artifacts/leg_hysing/case2_projected_average_score_16.json) · [单位核验](artifacts/leg_hysing/case2_projected_average_units_16.json)

### 复算命令

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_facet_midpoint_offsets.py --projected-average --check-against "$d/projected_average_ellipse_offsets.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature height_circular_projected_average_extension --include-terminal-field --check-against "$d/case2_projected_average_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_projected_average_history_16.json" --check-against "$d/case2_projected_average_score_16.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature height_circular_projected_average_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_projected_average_units_16.json"
```
