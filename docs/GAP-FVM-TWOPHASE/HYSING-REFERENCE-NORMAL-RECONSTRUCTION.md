# 给定参考轮廓的逐格气量，三种法向能重建多准确的裙部？

采用 Hysing 工况二在 3 s 的三组公开轮廓。对 TP2D、FreeLIFE、MooNMD 分别用多边形与网格精确求交，得到每个单元的气相面积分数。把它交给 Youngs、平方残差 ELVIRA 和绝对残差 ELVIRA，每个单元的气体总量相同。

对重建出的气相半平面和原轮廓求交。两者在每个单元内总面积相等，故面积对称差等于两倍的未覆盖面积。将低于 0.8125 m 的单元相加得到裙部误差。每直径 16、32、64 格使用同一物理切线；相邻网格用四格面积平均核对粗网格的参考气量。

练习：在同一参考和网格下对照两种 ELVIRA 的裙部误差，再比较加密一次后的变化。用下载的 full_difference_cm2 对全泡重复这一比较，检查排序是否一致。这里给入了终点的参考气量；在独立求解的三秒轨迹中，输运本身还会改变逐格气量。

| 参考 | 每直径格数 | 参考裙部面积 (cm²) | Youngs 差 (cm²) | ELVIRA 差 (cm²) | 绝对残差差 (cm²) |
|---|---:|---:|---:|---:|---:|
| TP2D | 16 | 22.0525 | 7.01128 | 6.98922 | 6.63384 |
| TP2D | 32 | 22.0525 | 1.25481 | 2.22248 | 2.17361 |
| TP2D | 64 | 22.0525 | 0.28977 | 0.439847 | 0.421458 |
| FreeLIFE | 16 | 51.9065 | 37.1438 | 40.3084 | 37.1108 |
| FreeLIFE | 32 | 51.9065 | 18.715 | 17.0167 | 10.3597 |
| FreeLIFE | 64 | 51.9065 | 8.32441 | 6.42108 | 6.1567 |
| MooNMD | 16 | 22.0307 | 23.881 | 23.2912 | 15.8796 |
| MooNMD | 32 | 22.0307 | 10.5193 | 10.4338 | 5.78063 |
| MooNMD | 64 | 22.0307 | 3.1312 | 3.6502 | 1.6953 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_reference_normal_error.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_reference_normal_reconstruction.json
```

[全部 27 个组合的全泡及裙部误差](artifacts/leg_hysing/case2_reference_normal_reconstruction.json) · [解析界面上的两种评分](ELVIRA-SINGLE-NEIGHBOUR-RESIDUAL.md)
