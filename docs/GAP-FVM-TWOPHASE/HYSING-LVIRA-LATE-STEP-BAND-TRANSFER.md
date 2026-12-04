# LVIRA 在最后一秒减半步长，能否改变裙部条带的排空过程？

固定工况二的材料、重力、表面张力、RT0 速度输运与曲率选项，使用 LVIRA 重构液气界面。每个网格从静止独立重算两遍，只对起始时刻落在 2–3 s 的步使用半步，逐个接受步检查存档的时钟、减半步数与最终相分数，并以 0.25 s 为一个窗口累计面通量。

取 y = 0.625 至 0.6875 m 条带，以每单位深度的气体面积为库存量。下表各通量均向上为正。各窗口以首次跨过四分之一秒分界的接受步结束，两个时钟的具体端点见对应原始记录。底面净通量减顶面净通量，加上压缩与限幅修正，就是条带内气体面积的变化。通过原始日志也可对其他十二个条带逐窗复算。

三组独立末态轮廓在这条带的气相面积为 TP2D 4.48427、FreeLIFE 18.16348、MooNMD 7.83511 cm²，可用于对照两档网格的 3 s 库存。各研究组轮廓给出的是末态面积；分窗面通量来自求解器自身的守恒收支。

| 每直径格数 | 窗口 (s) | 底面净向上 (cm²) | 顶面净向上 (cm²) | 修正 (cm²) | 减半步窗末库存 (cm²) | 原时钟对应窗末库存 (cm²) |
|---:|---|---:|---:|---:|---:|---:|
| 24 | 2.00–2.25 | -0.88531 | 19.68168 | 0.00000 | 1.99906 | 2.01494 |
| 24 | 2.25–2.50 | -0.00000 | -5.66860 | 0.00000 | 7.66766 | 7.66802 |
| 24 | 2.50–2.75 | 2.78172 | -7.65192 | 0.00000 | 18.10129 | 16.20151 |
| 24 | 2.75–3.00 | -5.03838 | -3.01715 | 0.00000 | 16.08007 | 16.14311 |
| 32 | 2.00–2.25 | 0.19217 | 30.13046 | 0.00000 | 4.07996 | 4.08480 |
| 32 | 2.25–2.50 | -4.55847 | -0.47851 | 0.00000 | 0.00000 | 0.00000 |
| 32 | 2.50–2.75 | -0.00000 | -0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 32 | 2.75–3.00 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_lvira_late_half_history_24.json" --check-against "$d/case2_lvira_late_half_band_flux_24.json"
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_lvira_late_half_history_32.json" --check-against "$d/case2_lvira_late_half_band_flux_32.json"
```

[24 格收支](artifacts/leg_hysing/case2_lvira_late_half_band_flux_24.json) · [32 格收支](artifacts/leg_hysing/case2_lvira_late_half_band_flux_32.json)
