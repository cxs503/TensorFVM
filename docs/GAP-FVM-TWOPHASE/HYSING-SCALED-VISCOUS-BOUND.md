# 如何在保留黏性稳定上界的同时放宽气泡的显式步长？

取工况二归档的 32、48 格 Youngs 与 ELVIRA 末态。采用相同面质量 M、黏性权重 W 与应变矩阵 B。对每个速度自由度选择正权 q。矩阵 C = M⁻¹ |B|ᵀ W |B| 逐项控制真实黏性算子的绝对值，因此 maxᵢ (Cq)ᵢ/qᵢ 是最大衰减率的上界。把每次测得的上界与原行和界取较小值，2 除以这个值给出显式黏性候选步长。

从全一权重起步，以当前 Cq 归一化更新权重，零黏性自由度保留正权。分别算 0、1、2、4 次。用独立组装的离散应变能矩阵最大特征值校验每个结果。设置 viscous_bound_iterations 或 RT0 命令行的 --viscous-bound-iterations 选择次数，默认值为 0。

另用每直径 8 和 16 格的完整水槽从静止推进，取 Youngs 输运及已解析的圆弧曲率延拓。在 0.025、0.05、0.075、0.1 s 对照 TP2D、FreeLIFE、MooNMD 的上升速度。求解和参考均在各自相邻时间点间线性插值。将十二个速度误差平方等权平均后开方。接受步数统计到越过最后一个观测时刻为止。

练习：逐行比较四次迭代所得候选与独立黏性上限，再比较起步算例的步数和误差。一次迭代需要另做应力矩阵界的乘法，实际运行时间需要另行计时。

| 每直径格数 | 输运 | 原候选 (ms) | 1 次 (ms) | 2 次 (ms) | 4 次 (ms) | 独立上限 (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 32 | youngs | 0.2524360 | 0.2524360 | 0.3012382 | 0.3051423 | 0.3064024 |
| 32 | elvira | 0.2516003 | 0.2516003 | 0.3011414 | 0.3051483 | 0.3064033 |
| 48 | youngs | 0.1135472 | 0.1135472 | 0.1339340 | 0.1355825 | 0.1358651 |
| 48 | elvira | 0.1147633 | 0.1147633 | 0.1341091 | 0.1355828 | 0.1358649 |

| 每直径格数 | 迭代次数 | 接受步数 | 三组参考的采样速度 RMS (mm/s) |
|---:|---:|---:|---:|
| 8 | 0 | 22 | 0.821061 |
| 8 | 4 | 21 | 0.822738 |
| 16 | 0 | 91 | 0.749487 |
| 16 | 4 | 83 | 0.750558 |

```bash
python -m pip install -e ".[dev]"
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
ref=ff-angular/src/assets/files/bubble2
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
files=(); for n in 32 48; do for m in youngs elvira; do files+=("$d/case2_transport_${m}_history_${n}.json"); done; done
python scripts/verify_hysing_scaled_viscous_bound.py "$ref" "${files[@]}" --check-against docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/hysing_scaled_viscous_bound.json
```

[候选步长、观测时刻和逐组误差](artifacts/leg_hysing/hysing_scaled_viscous_bound.json) · [末态算子谱](HYSING-TERMINAL-STRESS-SPECTRUM.md)
