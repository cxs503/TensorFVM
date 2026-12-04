# 每个单元已有的气体，最多能覆盖多少卫星气泡？

Hysing 工况二在 1 m × 2 m 槽内从静止推进至 3 s，初始气泡直径 0.5 m。用 TP2D 终态的左右两条卫星轮廓作参照。其面积分别为 11.05083 和 11.00167 cm²。这里检验气体在这两个指定位置的覆盖，不要求其他参考组给出相同的碎裂形态。

设一个单元中的气相面积分数为 g，TP2D 目标在同一单元占 t。任意两块面积的交集最多占 min(g,t)，至少占 max(0,g+t−1)。各格分别乘以单元面积再求和，可得到任意格内重排所允许的最小和最大覆盖。实际 PLIC 交集取自独立的多边形裁切计算。

每直径 48 格时，Youngs 与 ELVIRA 的左右卫星覆盖上界均小于 1.4×10⁻¹³ cm²。即便自由改变格内界面方向，也无法把足够气体放进这两条参考轮廓。对同一轮廓直接栅格化后，上界在舍入误差内恢复参考面积。

练习：对 32 格左侧 ELVIRA 行，用参考面积减去上界，得到至少缺失的面积；再用上界减去实测覆盖，估计不跨单元搬运时最多还能增加多少覆盖。用同样方法复核右侧。

| 每直径格数 | 终态场 | 卫星 | 下界 (cm²) | 裁切实测 (cm²) | 上界 (cm²) | 至少缺失 (cm²) |
|---:|---|---|---:|---:|---:|---:|
| 32 | rasterized_TP2D | 左 | 7.41687 | 10.7353 | 11.0508 | 1.06581e-14 |
| 32 | youngs | 左 | 0 | 0.131607 | 0.937574 | 10.1133 |
| 32 | elvira | 左 | 0.725413 | 1.45584 | 1.55553 | 9.49529 |
| 32 | rasterized_TP2D | 右 | 7.36446 | 10.6898 | 11.0017 | 1.06581e-14 |
| 32 | youngs | 右 | 2.1684e-15 | 1.49505e-14 | 0.0227821 | 10.9789 |
| 32 | elvira | 右 | 8.67362e-15 | 2.87467e-14 | 8.15862e-14 | 11.0017 |
| 48 | rasterized_TP2D | 左 | 8.94818 | 10.9483 | 11.0508 | 3.55271e-14 |
| 48 | youngs | 左 | 3.13214e-15 | 5.04377e-14 | 1.09143e-13 | 11.0508 |
| 48 | elvira | 左 | 1.39742e-14 | 4.21808e-14 | 1.00469e-13 | 11.0508 |
| 48 | rasterized_TP2D | 右 | 8.88299 | 10.8992 | 11.0017 | 6.21725e-14 |
| 48 | youngs | 右 | 2.12022e-14 | 7.58111e-14 | 1.39019e-13 | 11.0017 |
| 48 | elvira | 右 | 9.63735e-15 | 4.68244e-14 | 7.26415e-14 | 11.0017 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_satellite_area_bounds.py ff-angular/src/assets/files/bubble2 "$d" "$d/case2_fixed_satellite_windows.json" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_satellite_area_bounds.json
```

[全部逐侧面积与参考文件摘要](artifacts/leg_hysing/case2_satellite_area_bounds.json) · [独立多边形裁切对照](HYSING-FIXED-SATELLITE-WINDOWS.md)
