# 每直径 16 格的整槽 Hysing 轨迹对孤立单元通量有多敏感？

Hysing 工况二，1 × 2 m 封闭槽，初态气泡直径 0.5 m，每直径 16 格，自静止推进到 3 s。保持 RT0 毛细力、已解析供体曲率与法向对称性修正的 LVIRA 输运一致，只切换孤立混合单元的几何通量。每种配置独立运行两次，完整轨迹及评分均逐字节核对。

速度误差取对 TP2D、FreeLIFE 和 MooNMD 上升速度均值的均方根偏差。裙部误差取 y < 0.8125 m 的气相区域与三组公开轮廓的平均对称差面积。速度按 1000 mm/m，面积按 10000 cm²/m² 换算。

| 几何通量 | 步数 | 速度 RMS (mm/s) | 裙部误差 (cm²) | 模拟裙部面积 (cm²) |
|---|---:|---:|---:|---:|
| 原平面 | 3021 | 4.499737838 | 71.121266964 | 46.062822171 |
| 孤立格圆盘 | 3021 | 4.500486266 | 71.099412516 | 46.036967430 |

## 复现

```bash
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--case 2 --cells 16 --model rt0_capillary --transport-reconstruction lvira_l1 --face-curvature height_circular_resolved_extension --include-terminal-field)
python scripts/verify_hysing_bounded_shape.py "$ref" "${args[@]}" --isolated-disk-flux >/tmp/disk-history.json
python scripts/compare_hysing_jump_consensus.py "$ref" /tmp/disk-history.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_disk_coupled_history_16.json /tmp/disk-history.json
```

[完整圆盘通量轨迹](artifacts/leg_hysing/case2_disk_coupled_history_16.json) · [两组误差与参考哈希](artifacts/leg_hysing/case2_disk_coupled_compare_16.json) · [整格平移对照](HYSING-ISOLATED-DISK-TRANSLATION.md)
