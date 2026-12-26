# 气相何时进入和离开 TP2D 卫星附近的控制体？

每直径 32 格，从静止重放两条 Hysing 工况二 LVIRA 轨迹。沿用 TP2D 卫星包围框加两个等效半径、并对齐外侧网格面的窗口。每个接受步先核对物理时钟，再记录四个边界的气相净流入、分裂压缩项和体积分数限界修正。最后逐单元核对归档的三秒体积分数场。

每四分之一秒就在达到该时刻的首个接受步末汇总一次。用终态面积减去初态面积，对照四面流入与两项修正之和。表中峰值是全部接受步中的最大面积，包括气泡主体经过窗口时的贡献，因此应配合三秒终态和最后四个区间读数判断卫星形成过程。

练习：从下载的十二个区间中选出末秒气相净减少最多的区间，分别检查上、下、左、右边的有符号通量。对于两种时间步设定，比较损失发生的时间及主要流出方向。

| 时间步 | 卫星 | 最大面积 (cm²) | 峰值时刻 (s) | 终态 / 参考 (cm²) | 最大单步守恒残差 (m²) |
|---|---|---:|---:|---:|---:|
| 原步长 | 左 | 108.32166 | 1.476824 | 2.49717 / 11.05083 | 4.45e-18 |
| 原步长 | 右 | 108.32166 | 1.476824 | 2.49708 / 11.00167 | 4.84e-18 |
| 末秒半步长 | 左 | 108.32166 | 1.476824 | 2.49722 / 11.05083 | 4.45e-18 |
| 末秒半步长 | 右 | 108.32166 | 1.476824 | 2.49719 / 11.00167 | 4.84e-18 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
for mode in resolved_lvira lvira_late_half; do python scripts/verify_hysing_satellite_flux_history.py ff-angular/src/assets/files/bubble2 "$d/case2_${mode}_history_32.json" "$d/case2_satellite_gas_levels.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_lvira_satellite_window_fluxes_32.json; done
```

[逐时段通量预算与复验残差](artifacts/leg_hysing/case2_lvira_satellite_window_fluxes_32.json) · [终态面积独立对照](HYSING-SATELLITE-GAS-LEVELS.md)
