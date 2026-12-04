# 每直径 24 格时，哪些相区贡献了 Hysing 跨单位压差？

Hysing 工况二取 1 × 2 m 封闭槽，直径 0.5 m 的气泡由静止上升至 3 s。液气密度 1000、1 kg/m³，动力黏度 10、0.1 Pa·s，重力 0.98 m/s²，张力 1.96 N/m。使用相同 Youngs 输运、互补通量、RT0 毛细力和已解析曲率供体。分别在 SI 及长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³ 的单位下独立选择时间步。将末态压力统一转换为 Pa，按 SI 减换算取差，再减去空间均值。

两条轨迹的液相体积分数同时小于等于 10⁻⁶ 时记为气相，同时大于等于 1−10⁻⁶ 时记为液相，其余单元归入混合或相态不一致组。所有单元面积相等。

| 相区 | 单元数 | 压差 RMS (Pa) | 全域平方压差占比 |
|---|---:|---:|---:|
| 共同纯气 | 389 | 0.0324655 | 4.399% |
| 共同纯液 | 4044 | 0.0440721 | 84.273% |
| 混合或不一致 | 175 | 0.0776756 | 11.328% |

全域去均值 RMS 为 0.0449748 Pa，最大绝对去均值压差 0.523064 Pa。气泡上升速度按换算减 SI 取差，为 -0.00217623 mm/s，其中速度场贡献 -0.00242175 mm/s，气体权重贡献 0.000245526 mm/s。速度分解使用对称乘积差恒等式，分别对两条轨迹的气体面积归一化。误差分布描述共同物理终点，无法单凭一个终点确定最初偏差的来源。

## 对照与复算

先前独立运行的步数、两套单位的末态差和全部压力基准指标逐项重现。三组平方压差之和与全域单元数乘 RMS² 相符，速度分解余量小于 10⁻¹² m/s。三组外部气泡速度与末态轮廓的误差参见原工况。[独立轨迹与参考评分](HYSING-COMPLEMENTARY-SPLIT-24.md)

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_rt0_independent_clocks.py --case 2 --cells 24 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --pressure-gauge --pressure-regions --rise-speed-budget --complementary-split-flux --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_complementary_phase_pressure_24.json
```

[三相区、上升速度与原始压力指标](artifacts/leg_hysing/case2_complementary_phase_pressure_24.json)
