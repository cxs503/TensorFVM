# 末秒步长减半后，气泡裙部实际移动了多少面积？

三秒末态取自 Hysing 工况二的两条完整轨迹。两者均用 LVIRA 输运，只有 2–3 s 的时间步不同。先固定一种界面观察方法，分别重建原时间步与半时间步的气相多边形，求 y < 0.8125 m 区域内只被其中一条轨迹占据的面积。该面积衡量两个计算轮廓的差异。

再将两个计算轮廓各自与 TP2D、FreeLIFE 和 MooNMD 的公开轮廓求交。三个对称面积差的平均变化衡量对参考的偏差变化。对于每一个参考，偏差变化的绝对值都不能大于两条计算轮廓的对称差，本例逐项检查这条几何不等式。

先用 Youngs 重现既有评分，再用 LVIRA 观察同一组终态相分数。切换观察方法时冻结场和时间步，可以量化单元内界面重建对报告值的影响。练习：比较同一行的两列面积，查下载数据中哪一组参考变化最大，并判断平均值能否代表局部轮廓变化。

| 每直径格数 | 界面观察 | 两条计算裙部的对称差 (cm²) | 三参考平均误差变化 (cm²) |
|---:|---|---:|---:|
| 24 | youngs | 2.181260 | +0.011988 |
| 24 | lvira | 1.837891 | -0.144132 |
| 32 | youngs | 0.997635 | -0.006196 |
| 32 | lvira | 1.802936 | -0.002711 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_lvira_paired_outlines.py ff-angular/src/assets/files/bubble2 docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_lvira_paired_outlines.json
```

[逐参考数据及摘要](artifacts/leg_hysing/case2_lvira_paired_outlines.json) · [两档网格的原始轨迹与复算方法](HYSING-LVIRA-LAST-SECOND-STEP.md)
