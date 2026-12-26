# 用相同物理窗口比较不同网格上的卫星气泡

在 Hysing 工况二的 3 s 末态，从 TP2D 的左右卫星多边形分别构造两个物理区域。一是参考卫星自身的足迹，二是向四边各扩大两个等效圆半径的包围框。所有网格沿用同一组米制边界，矩形边缘穿过的单元按实际相交面积计入。

在 32、48 格上读取使用 Youngs 或 ELVIRA 输运的气相场，固定用 Youngs 线性界面重建做观测。先对卫星多边形求交，再对整个矩形求交，两次积分之差是窗口内位于参考足迹外的气相面积。参考多边形积分独立于计算场；将 TP2D 资料投影到计算网格的结果提供观察误差对照。

练习：选择一侧，比较不同网格下矩形中的气相总量与足迹覆盖率。两者能区分气相没有到达这个区域、以及气相到达附近却偏离参考位置这两种情况。面积以 cm² 给出。

| 每直径格数 | 场 | 卫星 | 窗口内气相 (cm²) | 参考足迹内 (cm²) | 足迹外、窗口内 (cm²) | 足迹覆盖 (%) |
|---:|---|---|---:|---:|---:|---:|
| 32 | 同网格 TP2D | 左 | 11.0508 | 10.7353 | 0.3155 | 97.145 |
| 32 | 同网格 TP2D | 右 | 11.0017 | 10.6898 | 0.3119 | 97.165 |
| 32 | Youngs | 左 | 2.8021 | 0.1316 | 2.6705 | 1.191 |
| 32 | Youngs | 右 | 2.8028 | 0.0000 | 2.8028 | 0.000 |
| 32 | ELVIRA | 左 | 2.8095 | 1.4558 | 1.3536 | 13.174 |
| 32 | ELVIRA | 右 | 2.4170 | 0.0000 | 2.4170 | 0.000 |
| 48 | 同网格 TP2D | 左 | 11.0508 | 10.9483 | 0.1025 | 99.073 |
| 48 | 同网格 TP2D | 右 | 11.0017 | 10.8992 | 0.1025 | 99.068 |
| 48 | Youngs | 左 | 0.7701 | 0.0000 | 0.7701 | 0.000 |
| 48 | Youngs | 右 | 0.4608 | 0.0000 | 0.4608 | 0.000 |
| 48 | ELVIRA | 左 | 0.8228 | 0.0000 | 0.8228 | 0.000 |
| 48 | ELVIRA | 右 | 0.8044 | 0.0000 | 0.8044 | 0.000 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_fixed_satellite_windows.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_fixed_satellite_windows.json
python -m pytest -q tests/test_hysing_gate.py -k satellite_footprint_intersects_partial_cells
```

[固定窗口、参考面积与逐侧气相积分](artifacts/leg_hysing/case2_fixed_satellite_windows.json) · [观察区域与分数阈值](HYSING-SATELLITE-GAS-LEVELS.md)
