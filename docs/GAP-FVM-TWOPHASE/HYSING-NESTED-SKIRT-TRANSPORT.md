# 在子网格输运后再汇总到父网格，能改善气泡裙部面积分布吗？

分别以 TP2D、FreeLIFE、MooNMD 的 Hysing 工况二末态轮廓生成初始气相面积。水平向右平移 4 mm、竖直向下平移 3 mm。每个父网格都有一份独立平移多边形后重新积分的终态参考。

在父网格、每方向加密 2 倍或 4 倍的子网格上，分别采用 Youngs、ELVIRA、LVIRA 做一次非分裂平移。每次都从对应分辨率的原始轮廓积分开始。把平移后的子单元面积相加汇总到同一父单元，保证不同输运分辨率的误差用同一把尺子衡量。

表中为每初始直径 24 格的观测网格，对三组参考逐一比较后取最大的裙部面积 L1 误差。裙部上沿为 0.8125 m。结果另含全槽和带符号的面积差、初始父子网格一致性以及气相总量漂移。

| 每方向输运加密倍数 | Youngs (cm²) | ELVIRA (cm²) | LVIRA (cm²) |
|---:|---:|---:|---:|
| 1 | 10.070404 | 10.728445 | 9.764876 |
| 2 | 3.901485 | 3.390785 | 3.547894 |
| 4 | 0.540784 | 0.514512 | 0.510845 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
python scripts/verify_hysing_nested_skirt_transport.py ff-angular/src/assets/files/bubble2 --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_nested_skirt_transport.json
```

[Hysing 裙部给定位移后的面积误差](artifacts/leg_hysing/hysing_nested_skirt_transport.json) · [父网格初始矩输运对照](HYSING-SKIRT-INITIALIZED-TRANSLATION.md)
