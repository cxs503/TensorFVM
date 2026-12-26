# 向下取整稳定步长，每直径 8 格的两套单位能否独立复现气泡轨迹？

Hysing 工况二，每直径 8 格，直径 0.5 m 的气泡在 1 × 2 m 槽中从静止上升至 3 s。保持修正法向的 LVIRA、已解析供体曲率、RT0 毛细力和标准物性。速度、长度和密度参考量为 0.7 m/s、0.5 m 和 1000 kg/m³。两套单位分别确定每步的稳定上限，均不读取另一条轨迹的状态。

实验配置把稳定上限换成物理秒，保留二进制有效数字的前八位并向下取整，再换回各自时间单位。若 Δt = m × 2ᵉ（0.5 ≤ m < 1），则取整值为 floor(256m) × 2ᵉ⁻⁸。单步相对缩减小于 1/128，临近终点仍按剩余时长截断。此设置改变了离散时间轨迹，因而另将 SI 解与 TP2D、FreeLIFE 和 MooNMD 比较。

| 步长 | SI / 换算步数 | 同步号最大时差 (s) | 最大液相分数差 | 去均值最大压差 (Pa) | 速度 RMS (mm/s) | 裙部平均对称差 (cm²) |
|---|---:|---:|---:|---:|---:|---:|
| 原稳定上限 | 774 / 774 | 1.1740253e-08 | 3.9054873e-07 | 3.5622986e-05 | 12.949444 | 191.03073 |
| 8 位向下取整 | 776 / 776 | 2.4424907e-15 | 3.4853835e-08 | 7.7819478e-06 | 13.198651 | 186.77009 |

单位回归的理想场差为零。速度误差取对三组参考均值的 RMS，裙部取 y<0.8125 m 区域的对称差面积。同一步号的物理时间可能不同，终态压力和相分数均在共同的 3 s 物理终点比较。

## 复现

独立重算两次，核对完整 SI 历史、公开参考评分和跨单位终态 JSON。回归用精确有理数检验取整值为可接受的最大值，并对本地与 SI 稳定估算检查不超过原上限。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
args=(--case 2 --cells 8 --model rt0_capillary --transport-reconstruction lvira_l1 --face-curvature height_circular_resolved_extension --step-significand-bits 8)
python scripts/verify_hysing_bounded_shape.py "$ref" "${args[@]}" --include-terminal-field >/tmp/rounded.json
python scripts/compare_hysing_jump_consensus.py "$ref" /tmp/rounded.json
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
diff -u "$d/case2_lvira_step_bins_history_8.json" /tmp/rounded.json
jq '[.runs.rounded.unit]' "$d/case2_lvira_physical_step_bins_8.json" >/tmp/expected.json
python scripts/verify_rt0_independent_clocks.py "${args[@]}" --canonical-material-units --length-unit .5 --velocity-unit .7 --density-unit 1000 --duration 3 --pressure-gauge --check-against /tmp/expected.json
python -m pytest -q tests/test_hysing_physical_step_bins.py
```

对参考均值的上升速度误差增加 0.24921 mm/s，裙部对称差减少 4.26063 cm²。单位回归比较同一求解器的两种表示，物理评分比较三种独立参考实现，应分别判断。

[两种步长的完整数据](artifacts/leg_hysing/case2_lvira_physical_step_bins_8.json) · [未经取整的整槽对照](HYSING-LVIRA-COVARIANCE-CASE2-8.md)

[每直径 8 格，物理步长取整会减小初始界面末位扰动吗？](HYSING-LVIRA-PERTURBED-CLOCKS-8.md)
