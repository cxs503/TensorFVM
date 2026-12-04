# 三组 Hysing 工况二的末态裙部，用子单元面积能恢复多准确的气相质心？

分别读取 TP2D、FreeLIFE、MooNMD 发表的工况二末态轮廓，以初始气泡直径 0.5 m 定义 16、24、32 格网格。对每条轮廓直接积分父单元内的气相面积与一阶矩，独立计算 2×2 和 4×4 子单元气相面积。三个研究组各自作为这一几何重构试验的参照。

对照三种初始化方式：将气体均匀分布在各子单元内；对子单元做 ELVIRA 单平面重构；由父单元邻域的近似气相质心估计方向，再用子单元面积拟合父单元内的平行双界面。三种方法使用相同的面积数据。

裙部定义为 y < 0.8125 m。先逐单元取气相一阶矩向量差的长度，再求和、除以该区域气相总分数并乘以单元边长，得到以 mm 计的面积加权质心误差。表中列出每直径 24 格、4×4 子单元的全部轮廓；JSON 另含各级网格、全槽误差及原始参考文件摘要。这是固定末态轮廓的观测试验。

| 参考轮廓 | 子单元均匀 (mm) | 子单元 ELVIRA (mm) | 父单元双界面 (mm) |
|---|---:|---:|---:|
| TP2D | 0.212052 | 0.003647 | 1.436926 |
| FreeLIFE | 0.265096 | 0.060694 | 1.105352 |
| MooNMD | 0.305088 | 0.018373 | 0.859032 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_nested_skirt_moments.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_nested_skirt_moments.json
```

[Hysing 末态轮廓的矩重构误差](artifacts/leg_hysing/hysing_nested_skirt_moments.json) · [已知气层法向对照](PLIC-SHEET-BAND-INITIALIZATION.md)
