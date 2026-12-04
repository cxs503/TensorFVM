# 24 格气泡的裙部有多少气体？用三个独立轮廓检验三种输运重构

使用完整 Hysing 工况二，固定每直径 24 格、RT0 毛细力和曲率供体，只更换 Youngs、ELVIRA 或 LVIRA 的输运重构。从静止推进至 3 s，按高度将水槽底部 0 至 0.8125 m 分为 13 个等高条带，气体面积以每单位槽深的 cm² 记录。

对 TP2D、FreeLIFE 和 MooNMD 各自发布的原始三秒轮廓，沿每条水平边界截取下方多边形面积，再相减得到每个条带的参考气体面积。对每条带分别取三个参考值的最小和最大值。超额是超过上界的部分，缺额是低于下界的部分，两者分别在 13 条带上求和。

逐个窗口用下边界净流入减上边界净流出，再加入压缩与限幅修正，从初始面积恢复库存。重点查看 0.625 至 0.6875 m 条带，其三个独立参考分别是 4.48427、18.16348、7.83511 cm²。面积落在逐条带参考范围内，仍须用轮廓对称面积差检验气体在条带内的横向位置。

| 重构 | 重点条带面积 (cm²) | 总缺额 (cm²) | 总超额 (cm²) | 末态库存与通量复算最大差 (m²) |
|---|---:|---:|---:|---:|
| youngs | 18.257808 | 0 | 0.094328 | 3.714e-16 |
| elvira | 19.688728 | 0 | 1.52525 | 3.323e-16 |
| lvira | 16.143114 | 0 | 2.56257e-11 | 2.967e-16 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_skirt_transfer_windows.py "$ref" "$d/case2_resolved_lvira_history_24.json" --check-against "$d/case2_resolved_lvira_band_flux_24.json"
python scripts/verify_hysing_band_inventory_flux.py "$ref" "$d" --cells 24 --check-against "$d/case2_method_band_inventories_24.json"
```

[三种重构和独立参考的面积](artifacts/leg_hysing/case2_method_band_inventories_24.json) · [LVIRA 面通量](artifacts/leg_hysing/case2_resolved_lvira_band_flux_24.json) · [两种基线重构](HYSING-RESOLVED-BAND-TRANSFERS-24.md)
