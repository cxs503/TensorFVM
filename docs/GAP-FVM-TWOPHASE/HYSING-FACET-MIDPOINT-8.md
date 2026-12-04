# 每直径 8 格的气泡中，应在拟合原点还是本格界面线段中点计算曲率？

对高度函数无法直接覆盖的单元，按邻近 PLIC 界面线段长度和距离确定局部切向坐标 t，拟合抛物线 z=a+bt+ct²。基线在拟合原点评价斜率 b；本选项在有重构线段的接收单元使用线段中点的切向坐标 tₘ，改用 b+2ctₘ 计算曲率 −2c/[h(1+s²)³ᐟ²]。其中 h 为坐标归一化采用的最小网格间距，s 为对应斜率。直接高度函数和已有供体延拓的值保持一致。

Hysing 工况二，封闭槽 1 m × 2 m，初始静止圆泡直径 0.5 m，每直径 8 格。液、气密度分别为 1000 和 1 kg/m³，动力黏度为 10 和 0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。保持 Youngs 输运和 RT0 压力。用 TP2D、FreeLIFE 和 MooNMD 的 0.01–3 s 速度均值计算 RMS，三秒末态以 0.8125 m 高度以下的轮廓面积对称差评价裙部。

单位回归单独以 SI 及气泡单位（0.5 m、0.7 m/s、1000 kg/m³）独立估计步长，恢复到 SI 后去除压差场均值，再取最大绝对差。压力单位是 490 Pa，量纲协变的理论场差为零。

解析几何对照以精确单元弧长乘计算曲率，与椭圆在该格内的真实转角比较；总转角为 2π。另用长短轴比 4、两种转角、每方向两种亚格偏移，在三档网格逐格确认误差变化只来自仍需局部拟合的弧段。下表每行把四种偏移中受影响弧段的绝对转角误差加总。

练习：用第一表两行相减，分别判断速度、裙部面积与压力单位误差如何变化。再从下载数据中读取最大面速度差，保留 m/s 单位；区分物理参考误差和同一问题换算单位后的数值差。

| 曲率评价点 | 速度 RMS (mm/s) | 平均裙部面积差 (cm²) | 跨单位最大去均值压差 (Pa) |
|---|---:|---:|---:|
| 拟合原点 | 17.0193 | 171.114 | 6.615095e-08 |
| 本格线段中点 | 17.0695 | 171.59 | 6.709339e-06 |

| 网格 | 椭圆转角 | 改变的弧段格数（四种偏移合计） | 原点误差 (rad) | 中点误差 (rad) |
|---:|---:|---:|---:|---:|
| 32 | 0° | 36 | 4.3796 | 4.37271 |
| 32 | 31° | 25 | 2.38253 | 2.42606 |
| 64 | 0° | 4 | 0.167025 | 0.1667 |
| 64 | 31° | 8 | 0.26823 | 0.256896 |
| 128 | 0° | 0 | 0 | 0 |
| 128 | 31° | 5 | 0.0783862 | 0.0799096 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_facet_midpoint_offsets.py --check-against "$d/ellipse_facet_midpoint_offsets.json"
python scripts/verify_hysing_ellipse_arc_extension.py --weighted-frame --resolved-donors --facet-midpoint --check-against "$d/ellipse_facet_midpoint_turning.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 8 --model rt0_capillary --face-curvature height_circular_facet_midpoint_extension --include-terminal-field --check-against "$d/case2_facet_midpoint_history_8.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_facet_midpoint_history_8.json" --check-against "$d/case2_facet_midpoint_score_8.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_facet_midpoint_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_facet_midpoint_units_8.json"
```

[case2_facet_midpoint_comparison_8](artifacts/leg_hysing/case2_facet_midpoint_comparison_8.json) · [case2_facet_midpoint_history_8](artifacts/leg_hysing/case2_facet_midpoint_history_8.json) · [case2_facet_midpoint_score_8](artifacts/leg_hysing/case2_facet_midpoint_score_8.json) · [case2_facet_midpoint_units_8](artifacts/leg_hysing/case2_facet_midpoint_units_8.json) · [ellipse_facet_midpoint_offsets](artifacts/leg_hysing/ellipse_facet_midpoint_offsets.json) · [ellipse_facet_midpoint_turning](artifacts/leg_hysing/ellipse_facet_midpoint_turning.json)
