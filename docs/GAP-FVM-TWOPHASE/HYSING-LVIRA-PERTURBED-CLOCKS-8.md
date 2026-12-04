# 每直径 8 格，物理步长取整会减小初始界面末位扰动吗？

Hysing 工况二，1 × 2 m 密闭槽，直径 0.5 m 的气泡从静止上升到 3 s。使用整槽 RT0 毛细力、已解析供体曲率、修正法向 LVIRA 和标准物性。比较各自选取稳定上限及在物理秒中向下保留八位二进制有效数字。每条轨迹使用自己的流场与时钟。

在圆心的四个对称单元施加交替符号的一个浮点间距扰动。按行和列求和都严格为零，因此初始气体面积和按单元中心定义的两个一阶矩保持。初值扰动列比较同一 SI 单位下的两条轨迹。跨单位列使用完全相同的初态，以 0.5 m、0.7 m/s、1000 kg/m³ 为第二套参考量。压差均扣除空间均值。最后一列用未扰动 SI 轨迹与 TP2D、FreeLIFE、MooNMD 的上升速度均值比较。

| 稳定步长 | 原 / 扰动步数 | 末态相分数差 | 初值扰动压差 (Pa) | 跨单位压差 (Pa) | 原始 SI 速度 RMS (mm/s) |
|---|---:|---:|---:|---:|---:|
| 原上限 | 774 / 774 | 7.7155122e-07 | 6.0983474e-05 | 3.5622986e-05 | 12.9494442 |
| 八位向下取整 | 776 / 776 | 1.2690778e-07 | 5.2182172e-05 | 7.7819478e-06 | 13.1986508 |

初值扰动导致的终态压差变为原来的 0.8557 倍，跨单位压差变为 0.2185 倍。两种差值来自不同的对照试验，这些倍数只适用于本工况、网格和指定扰动。

## 复现

从仓库根目录运行。两组 SI 初值对照均独立重跑两次，终态、时钟与四格初值逐字节一致。原 Youngs 八格默认配置也复现了原始档案。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for mode in original rounded; do
  jq --arg mode "$mode" '[.runs[$mode].unit]' "$d/case2_lvira_physical_step_bins_8.json" >/tmp/control.json
  flags=()
  if test "$mode" = rounded; then flags=(--step-significand-bits 8); fi
  python scripts/verify_hysing_balanced_phase_perturbation.py /tmp/control.json --cells 8 --transport-reconstruction lvira_l1 "${flags[@]}" --check-against "$d/case2_lvira_perturbed_clocks_8.json"
done
```

[四格初值和全部场差](artifacts/leg_hysing/case2_lvira_perturbed_clocks_8.json) · [独立物理评分与步长设置](HYSING-PHYSICAL-STEP-BINS-8.md)
