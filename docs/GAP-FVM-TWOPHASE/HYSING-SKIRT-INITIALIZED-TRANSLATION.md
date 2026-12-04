# 把三组气泡末态轮廓平移相同距离，裙部面积分布改变了多少？

按三个研究组各自的 Hysing 工况二末态轮廓构造气相分布。规定水平向右 4 mm、竖直向下 3 mm 的均匀位移。先平移参考多边形，再在每个网格上独立积分终态气相面积。试验采用给定位移来隔离输运误差。

对每个父单元的 4×4 子单元气相面积，分别采用子单元内均匀分布、子单元 ELVIRA、邻域质心定向的父单元双界面三种初始矩。额外直接从多边形积分初始矩，作为输入精度对照。四种方法都只走一次相同的基于矩的输运。

在 y < 0.8125 m 的裙部逐单元求计算与参考气相面积之差的绝对值，再求和。表中为每个初始气泡直径 24 格的面积 L1 误差。JSON 同时报告 16 和 32 格、带符号的裙部误差、全槽误差及总面积漂移。观察局部误差能否在总量中抵消。

| 参考轮廓 | 均匀 (cm²) | ELVIRA (cm²) | 双界面 (cm²) | 多边形初始矩 (cm²) |
|---|---:|---:|---:|---:|
| TP2D | 0.826476 | 0.741402 | 2.154183 | 0.739275 |
| FreeLIFE | 5.421473 | 4.912165 | 7.060261 | 4.848128 |
| MooNMD | 6.183509 | 5.647828 | 7.157215 | 5.688420 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_skirt_initialized_translation.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_skirt_initialized_translation.json
```

[Hysing 裙部给定位移后的面积误差](artifacts/leg_hysing/hysing_skirt_initialized_translation.json) · [初始气相质心误差](HYSING-NESTED-SKIRT-MOMENTS.md)
