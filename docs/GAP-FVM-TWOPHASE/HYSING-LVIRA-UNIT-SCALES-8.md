# 哪些参考量的改变会带来可测的气泡场偏差？

Hysing 工况二，每直径 8 格，采用初版绝对残差 LVIRA、RT0 毛细力与已解析供体曲率。在静止的 1 × 2 m 槽中释放直径 0.5 m 的气泡，将 SI 轨迹与四组独立换算单位轨迹分别推进到 3 s。保持长度参考量 0.5 m，交叉选取速度、密度参考量；压力还原因子为 ρ₀U₀²，时间因子为 L₀/U₀。

```text
相同物理初态 ┬→ SI 推进 ────────────────────┐
             └→ 改写数值单位 → 推进 → 换回 SI ┴→ 比较压力、速度、气液分数
```

压力差减去空间均值。二进制幂的乘除在浮点数正常范围内可通过指数变化完成；其余换算会引入舍入。两个独立的自适应时间网格随后可能分离。表中每行均从初态重新计算两次并核对整份 JSON。

| U₀ (m/s) | ρ₀ (kg/m³) | SI / 换算步数 | 终态最大分数差 | 去均值最大压差 (Pa) |
|---:|---:|---:|---:|---:|
| 0.5 | 1024.0 | 775 / 775 | 0 | 0 |
| 0.7 | 1024.0 | 775 / 774 | 0.11927107 | 16.505715 |
| 0.5 | 1000.0 | 775 / 775 | 0 | 5.6732397e-14 |
| 0.7 | 1000.0 | 775 / 774 | 0.11927107 | 16.505715 |

各行按同一物理终点对齐。一次只改变速度或密度参考量可检验各自敏感性；两者同时改变的误差不要求等于两项误差之和。

## 复算

```bash
git checkout a70e51e960b2625203552269e81a95e27235bf98
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=(--case 2 --cells 8 --duration 3 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira_l1 --canonical-material-units --length-unit .5 --pressure-gauge)
for u in .5 .7; do for rho in 1024 1000; do python scripts/verify_rt0_independent_clocks.py "${args[@]}" --velocity-unit "$u" --density-unit "$rho" >"/tmp/lvira-$u-$rho.json"; done; done
```

[量化误差与运行条件](artifacts/leg_hysing/case2_lvira_reference_scales_8.json) · [初版完整气泡轨迹](HYSING-LVIRA-ABSOLUTE-CASE2-8.md)
