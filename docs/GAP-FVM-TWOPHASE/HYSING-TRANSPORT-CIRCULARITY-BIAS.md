# 末态圆度误差有多少来自形状，有多少来自测量方法？

在同一 Hysing 工况二、每直径 24 格和 32 格的六条三秒轨迹上比较 Youngs、ELVIRA 和 LVIRA 输运。首先从存档液相分数字段重新计算生产版圆度，核对轨迹最后一个样本。对每个独立研究组，将其末态轮廓按几何面积映射到同一网格后，用同一算子重测圆度，并核对该组参考文件的哈希。

总偏差是模拟圆度减发表时序末值。依次加入同网格参考和原始轮廓圆度，可以分为三项：模拟减同网格参考、同网格参考减原始轮廓、原始轮廓减发表时序。三项带符号相加必须恢复总偏差。末态表按组给出；数据文件还列出 0.01–3 s 内两条曲线各自的最小值及其时刻偏移。

比较同一网格的三种方法时，参考轮廓和测量偏差相同。加密网格时重新检查两项参考偏差，避免把观测算子的变化计入输运误差。

| 每直径格数 | 法向 | 参考组 | 总偏差 | 模拟减同网格参考 | 同网格参考减轮廓 | 轮廓减发表值 |
|---:|---|---|---:|---:|---:|---:|
| 24 | youngs | TP2D | +0.196967 | +0.045442 | +0.151526 | -0.000000 |
| 24 | youngs | FreeLIFE | +0.446880 | +0.029557 | +0.417633 | -0.000310 |
| 24 | youngs | MooNMD | +0.397218 | +0.046698 | +0.350575 | -0.000054 |
| 24 | elvira | TP2D | +0.159342 | +0.007817 | +0.151526 | -0.000000 |
| 24 | elvira | FreeLIFE | +0.409256 | -0.008067 | +0.417633 | -0.000310 |
| 24 | elvira | MooNMD | +0.359594 | +0.009073 | +0.350575 | -0.000054 |
| 24 | lvira | TP2D | +0.153432 | +0.001906 | +0.151526 | -0.000000 |
| 24 | lvira | FreeLIFE | +0.403345 | -0.013978 | +0.417633 | -0.000310 |
| 24 | lvira | MooNMD | +0.353683 | +0.003162 | +0.350575 | -0.000054 |
| 32 | youngs | TP2D | +0.139212 | -0.001558 | +0.140770 | -0.000000 |
| 32 | youngs | FreeLIFE | +0.389125 | +0.049717 | +0.339719 | -0.000310 |
| 32 | youngs | MooNMD | +0.339463 | +0.003079 | +0.336438 | -0.000054 |
| 32 | elvira | TP2D | +0.140694 | -0.000075 | +0.140770 | -0.000000 |
| 32 | elvira | FreeLIFE | +0.390607 | +0.051199 | +0.339719 | -0.000310 |
| 32 | elvira | MooNMD | +0.340945 | +0.004561 | +0.336438 | -0.000054 |
| 32 | lvira | TP2D | +0.140568 | -0.000202 | +0.140770 | -0.000000 |
| 32 | lvira | FreeLIFE | +0.390481 | +0.051073 | +0.339719 | -0.000310 |
| 32 | lvira | MooNMD | +0.340819 | +0.004435 | +0.336438 | -0.000054 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_transport_circularity_bias.py "$ref" "$d"/case2_curvature_resolved_history_24.json "$d"/case2_resolved_{elvira,lvira}_history_24.json "$d"/case2_transport_{youngs,elvira}_history_32.json "$d"/case2_resolved_lvira_history_32.json --check-against "$d"/case2_transport_circularity_bias.json
```

[末态三项偏差及全程最小圆度](artifacts/leg_hysing/case2_transport_circularity_bias.json)
