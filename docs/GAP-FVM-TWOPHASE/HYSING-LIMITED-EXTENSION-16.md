# Hysing 工况二，每直径 16 格的限制斜率外推曲率

用 1 × 2 m 封闭槽中的静止气泡检验由同侧已解析供体给出的曲率外推。初始直径 0.5 m，圆心 (0.5,0.5) m。液气密度 1000/1 kg/m³、动力黏度 10/0.1 Pa·s、重力 0.98 m/s²、表面张力 1.96 N/m。保持 Youngs 输运、RT0 毛细项和邻域拟合相同，从静止推进到物理时间 3 s。两组使用相同的切线力投影回退，分别采用常值曲率供体与同侧三个供体的限制斜率外推。

| 曲率取值方式 | 0.01–3 s 速度对三组均值 RMS (mm/s) | 3 s 裙部平均对称差 (cm²) | 跨单位最大去均值压差 (Pa) |
|---|---:|---:|---:|
| 常值供体 | 3.969199 | 60.390598 | 3.172265e-06 |
| 限制斜率供体 | 3.959596 | 60.329360 | 1.867222e-05 |

TP2D、FreeLIFE 和 MooNMD 提供速度和末态轮廓。裙部按 y<0.8125 m 截取后，对三组分别计算面积对称差并取平均。压力比较来自两套独立轨迹，长度、速度和密度的单位取 0.5 m、0.7 m/s 和 1000 kg/m³。三项指标分别检验物理轨迹、末态形状和单位一致性。两次完整限制斜率外推计算及后处理的结果逐字节相同。

[解析椭圆及曲率方法](ELLIPSE-LIMITED-GRAPH-EXTENSION.md) · [完整轨迹](artifacts/leg_hysing/case2_limited_extension_history_16.json) · [逐项误差](artifacts/leg_hysing/case2_limited_extension_score_16.json) · [单位回归](artifacts/leg_hysing/case2_limited_extension_units_16.json)

## 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
m=height_circular_limited_extension
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 16 --model rt0_capillary --face-curvature "$m" --include-terminal-field --check-against "$d/case2_limited_extension_history_16.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_limited_extension_history_16.json" --check-against "$d/case2_limited_extension_score_16.json"
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 16 --duration 3 --model rt0_capillary --face-curvature "$m" --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --check-against "$d/case2_limited_extension_units_16.json"
```
