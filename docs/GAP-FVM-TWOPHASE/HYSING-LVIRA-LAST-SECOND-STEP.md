# 只在最后一秒将时间步减半，LVIRA 的速度和裙部误差如何变化？

在 Hysing 工况二中使用每直径 24 格和 32 格的完整水槽、RT0 速度离散、已解析的曲率供体和 LVIRA 输运。每种设置从静止开始，推进到 3 s。对照组使用原稳定时间步，试验组在步起点进入 2–3 s 后，将每步稳定时间步乘以 0.5。

逐点核对改变步长前两条轨迹的物理时钟和观测量。上升速度 RMS 对照三个研究组的平均速度，末态裙部面积误差为各自轮廓在 0.8125 m 以下的对称面积差的均值。先比较固定网格上的时间步效应，再比较不同网格的变化。

| 每直径格数 | 时间步 | 轨迹相同至 (s) | 总步数 | 速度 RMS (mm/s) | 裙部面积差 (cm²) |
|---:|---|---:|---:|---:|---:|
| 24 | 原时间步 | 2.0000319 | 6700 | 2.33747 | 46.34805 |
| 24 | 末秒半步长 | 2.0000319 | 8957 | 2.33163 | 46.36004 |
| 32 | 原时间步 | 2.0002092 | 11886 | 2.37353 | 37.72029 |
| 32 | 末秒半步长 | 2.0002092 | 15896 | 2.36451 | 37.71409 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 24 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --include-terminal-field --time-refinement 2 3 .5 --check-against "$d/case2_lvira_late_half_history_24.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_lvira_late_half_history_24.json" --check-against "$d/case2_lvira_late_half_score_24.json"
python scripts/verify_hysing_bounded_shape.py "$ref" --case 2 --cells 32 --model rt0_capillary --face-curvature height_circular_resolved_extension --transport-reconstruction lvira --include-terminal-field --time-refinement 2 3 .5 --check-against "$d/case2_lvira_late_half_history_32.json"
python scripts/compare_hysing_jump_consensus.py "$ref" "$d/case2_lvira_late_half_history_32.json" --check-against "$d/case2_lvira_late_half_score_32.json"
```

[时间步对照](artifacts/leg_hysing/case2_lvira_last_second_comparison.json)
