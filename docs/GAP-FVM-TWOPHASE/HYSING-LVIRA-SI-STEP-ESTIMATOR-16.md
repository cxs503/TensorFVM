# 把稳定步长估算换到 SI，能否减少每直径 16 格的气泡单位偏差？

Hysing 工况二，每直径 16 格，长、速、密度参考量分别为 0.5 m、0.7 m/s 和 1000 kg/m³。从静止推进至 3 s，采用修正法向的 LVIRA 以及已解析供体曲率和 RT0 毛细力。两套单位独立取步，分别测试原单位步长估算和 SI 步长估算。换算后的压力以 Pa 计，去除常数偏移后取全场最大绝对差。理想的单位一致性参考为零。

| 步长估算 | SI / 换算步数 | 首个不同时刻的步号 | 最大液相分数差 | 最大速度分量差 (m/s) | 去均值最大压差 (Pa) |
|---|---:|---:|---:|---:|---:|
| 各自单位 | 3021 / 3021 | 7 | 0.016838018 | 0.0071889447 | 7.4482421 |
| SI | 3021 / 3021 | 7 | 0.016838031 | 0.0071889403 | 7.4482474 |

两条轨迹仍由各自当时的场决定下一步长。即使首个时钟分歧被推迟，压力和相分数也需独立核对。

## 复现

在仓库根目录运行。每种配置均重复求解两次，逐字节核对全份 JSON。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=(--case 2 --cells 16 --model rt0_capillary --transport-reconstruction lvira_l1 --face-curvature height_circular_resolved_extension --duration 3 --length-unit .5 --velocity-unit .7 --density-unit 1000 --canonical-material-units --pressure-gauge)
python scripts/verify_rt0_independent_clocks.py "${args[@]}" >/tmp/lvira-local.json
python scripts/verify_rt0_independent_clocks.py "${args[@]}" --si-step-estimator >/tmp/lvira-si.json
python -c 'import json; from pathlib import Path; d=json.loads(Path("docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_lvira_si_step_estimator_16.json").read_text()); assert all(d[k]==json.loads(Path("/tmp/lvira-"+k+".json").read_text()) for k in d)'
```

[压力、相分数、速度和时钟全表](artifacts/leg_hysing/case2_lvira_si_step_estimator_16.json) · [整槽独立参考对照](HYSING-LVIRA-COVARIANCE-CASE2-16.md)
