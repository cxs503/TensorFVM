# 给三组气泡轮廓相同的平移速度，怎样单独检验气相输运？

取 TP2D、FreeLIFE、MooNMD 的工况二三秒多边形作为初始形状。规定 1 s 内向右移动 1/16 m、向上移动 1/32 m，保持原形。每直径 16、32、64 格分别走 8、16、32 步，x 和 y 的单步 Courant 数分别为 0.25、0.125。

用二维分裂 PLIC 逐步输运，交替采用 xy 和 yx 方向次序。将原始多边形顶点平移到理论终点，与网格精确求交。因两轴的总位移都跨整数个网格，另将初始参考气量整格平移，逐格核对两套精确答案。

裙部随参考轮廓一起平移，切线从 0.8125 m 移到 0.84375 m。先按各格气相面积之差的绝对值求和，得到表中的库存误差。下载中另给出统一按 Youngs 法向测量的轮廓面积对称差、全泡库存误差和净气量变化。

练习：在同一网格上对照平方残差与绝对残差；对于误差次序发生变化的参考轮廓，比较三个网格。把结果同仅作一次几何重建的案例比较，检查逐步输运后的方法排序。

| 参考 | 每直径格数 | 步数 | Youngs 裙部库存差 (cm²) | ELVIRA 差 (cm²) | 绝对残差差 (cm²) |
|---|---:|---:|---:|---:|---:|
| TP2D | 16 | 8 | 14.6155 | 15.0083 | 6.23966 |
| TP2D | 32 | 16 | 5.32542 | 6.15656 | 5.46136 |
| TP2D | 64 | 32 | 1.45919 | 1.59034 | 1.51891 |
| FreeLIFE | 16 | 8 | 36.7436 | 32.4143 | 27.1069 |
| FreeLIFE | 32 | 16 | 23.5866 | 21.1204 | 17.4895 |
| FreeLIFE | 64 | 32 | 16.353 | 13.1276 | 12.3174 |
| MooNMD | 16 | 8 | 23.2914 | 20.7904 | 27.8503 |
| MooNMD | 32 | 16 | 20.2694 | 18.2262 | 18.5241 |
| MooNMD | 64 | 32 | 12.035 | 9.80981 | 12.3803 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_reference_translation.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_reference_shape_translation.json
```

[全泡、裙部误差与净气量](artifacts/leg_hysing/case2_reference_shape_translation.json) · [固定库存的同轮廓几何对照](HYSING-REFERENCE-NORMAL-RECONSTRUCTION.md)

[用绝对体积分数残差重构界面法向，能否改善气泡输运？](HYSING-LVIRA-ABSOLUTE-TRANSLATION.md)

[在完整气泡上升工况中如何检验绝对残差界面重构？](HYSING-LVIRA-ABSOLUTE-CASE2-8.md)
