# 在相同的气泡端点上更换局部坐标系，压力差会减小多少？

载入两条单位换算轨迹在三秒时的相分数和同一份 SI 速度场。每直径取 24 格，时间步固定为 0.1 ms。每种曲率模型各解两次，取两次压力之差，减去空间均值，再比较 RMS 和峰值。原曲率模型的压差还须重现此前独立的交叉端点试验。

先用最近面片定义未解析区域的拟合坐标系，再用附近界面长度和距离加权。两种方案都使用相同的已解析高度函数供体。结合解析椭圆上的误差，判断坐标系是否会放大端点相场的细微差别。此处只替换下一步的算子，不能据此推断整段轨迹的形状误差。

| 未解析区域的坐标系 | 去均值 RMS (Pa) | 去均值峰值 (Pa) |
|---|---:|---:|
| 最近面片 | 0.5997613 | 18.1461107 |
| 面片加权 | 0.0662580 | 1.8770567 |

```sh
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_curvature_state_replay.py docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_crossed_state_3s.json docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_24_paired_physical_state.npz --weighted-frame --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/case2_weighted_frame_pressure_replay.json
```

[六种曲率模型的回放数据](artifacts/leg_hysing/case2_weighted_frame_pressure_replay.json) · [解析椭圆验证](HYSING-RESOLVED-WEIGHTED-FRAME.md)
