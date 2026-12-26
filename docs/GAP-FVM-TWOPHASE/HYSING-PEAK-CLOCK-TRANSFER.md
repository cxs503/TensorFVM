# Hysing 工况二的两个速度峰能否用同一个时间差解释？

封闭水槽为 1 × 2 m，初始静止气泡直径 0.5 m，圆心在 (0.5, 0.5) m。液气密度 1000/1 kg/m³，动力黏度 10/0.1 Pa·s，重力 0.98 m/s²，表面张力 1.96 N/m。采用已归档的全槽 Youngs 界面输运、RT0 毛细项和相同曲率方法，比较每直径 16、24、32、48 格的气相平均上升速度。

在 0.01–1.5 和 1.5–3 s 各取最早的速度最大值，逐组计算参考峰时减求解峰时。正值表示求解峰提前。用第一个峰的差值平移求解轨迹，再在两个固定物理窗口 [0.25, 1.25] 和 [1.75, 2.75] s 计分。另用第二峰自身的差值作对照。窗口保留两端余量，所有数据均在已覆盖的时间内插值。RMS 用两条分段线性曲线的全部节点精确积分，每行三个 RMS 均以 mm/s 表示。

| 每直径格数 | 参考 | 第一峰平移 (ms) | 第二峰平移 (ms) | 第二窗口原始 RMS | 沿用第一峰平移 | 按第二峰平移 |
|---:|---|---:|---:|---:|---:|---:|
| 16 | TP2D | +50.45 | -94.96 | 6.598 | 6.433 | 7.522 |
| 16 | FreeLIFE | +45.37 | -181.10 | 7.709 | 8.153 | 7.433 |
| 16 | MooNMD | +48.90 | -105.48 | 4.348 | 4.663 | 4.810 |
| 24 | TP2D | +23.96 | +60.78 | 5.402 | 4.805 | 4.180 |
| 24 | FreeLIFE | +18.88 | -25.36 | 4.253 | 4.426 | 4.276 |
| 24 | MooNMD | +22.40 | +50.27 | 2.726 | 1.985 | 1.263 |
| 32 | TP2D | +18.73 | +88.11 | 3.995 | 3.839 | 4.430 |
| 32 | FreeLIFE | +13.65 | +1.98 | 5.897 | 6.168 | 5.933 |
| 32 | MooNMD | +17.17 | +77.60 | 1.712 | 1.742 | 3.071 |
| 48 | TP2D | +11.12 | +35.43 | 4.390 | 4.345 | 4.423 |
| 48 | FreeLIFE | +6.04 | -50.71 | 5.747 | 5.901 | 4.848 |
| 48 | MooNMD | +9.56 | +24.91 | 1.461 | 1.547 | 1.841 |

对齐第一峰后，第一窗口的速度 RMS 在 12 对中有 11 对上升。沿用同一平移量到第二窗口，只在 5 对中降低误差。48 格时，相对三组参考的第一峰均提前 6.04–11.12 ms，而第二峰的平移量从 −50.71 到 +35.43 ms。峰时吻合只约束一个事件，速度曲线还包含幅值、上升段与下降段形状的差异。原始物理时钟上的 RMS 用于验收；平移量使用了外部参考，只用于诊断。

[逐组双窗口数据及输入摘要](artifacts/leg_hysing/case2_peak_clock_transfer.json) · [三组独立参考](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

## 复算

安装项目及开发依赖后，在仓库根目录运行。回归包括固定延迟、两峰反向漂移、线性速度误差的精确积分和区间覆盖。两次从已归档轨迹执行的后处理输出逐字节一致。

```sh
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_peak_clock_transfer.py ff-angular/src/assets/files/bubble2 "$d/rt0_capillary_resolved_face_history_16.json" "$d/case2_curvature_resolved_history_24.json" "$d/case2_transport_youngs_history_32.json" "$d/case2_transport_youngs_history_48.json" > /tmp/peak-clock.json
diff -u "$d/case2_peak_clock_transfer.json" /tmp/peak-clock.json
python -m pytest -q tests/test_hysing_peak_sampling.py tests/test_hysing_peak_clock_transfer.py
```
