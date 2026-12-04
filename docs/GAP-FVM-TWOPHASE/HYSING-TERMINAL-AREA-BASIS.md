# 气泡圆度为何会大于 1？

在 Hysing 第二工况的 1 × 2 m 槽内，初始直径 0.5 m 的轻气泡受浮力上升。液相与气相密度为 1000 与 1 kg/m³，动力黏度为 10 与 0.1 Pa·s，重力加速度为 0.98 m/s²，表面张力为 1.96 N/m。取互补分裂通量解在 3 s 的整槽液相体积分数，以及 TP2D、FreeLIFE 和 MooNMD 在同一时刻给出的独立轮廓。我们要判断粗网格上的圆度读数有多少取决于面积的测量方式。

```text
二维密闭槽横截面        每种网格上的同一份气相分数
┌─────────┐            ├─ 对各单元积分 → 气相总面积 V
│  气泡 ↑ │            └─ 追踪 0.5 等值线 → 闭合面积 A 和总周长 P
│         │
└─────────┘
```

轨迹中的圆度由求解器在平滑并平均到角点的场上提取周长；表中另外两列直接追踪原始单元中心场的等值线。以原始等值线的周长计算 Cᵥ = 2√(πV)/P。若用同一组闭合多边形测量面积和周长，则 Cₐ = 2√(πA)/P，且 Cᵥ/Cₐ = √(V/A)。三组参考各自先按多边形与单元的交叠面积投到同一网格，再用同一算法求 Cₐ。三组发表曲线按物理时间插值至 3 s，MooNMD 的数表继续到 4.039896 s，取最后一行会读到另一个时刻。表中最后一列为求解器 Cₐ 减去各参考网格 Cₐ 的最小、最大差，保留符号。

| 每直径格数 | V (m²) | A (m²) | P (m) | 轨迹圆度 | 原始 Cᵥ | 同轮廓 Cₐ | 与三组参考的同轮廓圆度差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.196350 | 0.171390 | 2.076698 | 1.028661 | 0.756391 | 0.706682 | -0.178955 至 -0.160472 |
| 16 | 0.196350 | 0.192242 | 1.982501 | 0.893892 | 0.792331 | 0.783999 | -0.057287 至 +0.000593 |
| 24 | 0.196350 | 0.191852 | 2.083031 | 0.911594 | 0.754092 | 0.745405 | -0.074729 至 +0.079402 |
| 32 | 0.196350 | 0.194836 | 1.913976 | 0.853973 | 0.820698 | 0.817529 | +0.073980 至 +0.258293 |

## 从一个单元复算

设边长为 h 的中心单元全是气体，四周是液体。气相总面积是 h²，0.5 等值线连接中心与相邻单元中心的四个中点，得到面积 h²/2、周长 2√2 h 的菱形。因此 Cᵥ = √(π/2) ≈ 1.2533，Cₐ = √π/2 ≈ 0.8862。把 h 从 0.125 改成 12.5，两个圆度都应保持相同。试用表中首行还原 Cᵥ，再判断 32 格时与独立轮廓还差多少。比较仅覆盖终态，气泡上升过程中的误差另见三项轨迹复算。

## 完整复现

在仓库根目录使用安装了科学计算依赖的 Python 环境运行以下命令。回归独立核对上述菱形的两个面积、周长和两种圆度。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_terminal_area_basis.py ff-angular/src/assets/files/bubble2 "$d"/case2_complementary_split_{8,16,24,32}_history.json > /tmp/area-basis.json
diff -u "$d/case2_complementary_area_basis.json" /tmp/area-basis.json
python -m pytest -q tests/test_hysing_terminal_area_basis.py
```

[原始读数与输入文件校验值](artifacts/leg_hysing/case2_complementary_area_basis.json) · [三项轨迹的联合参考范围](HYSING-COMPLEMENTARY-JOINT-OBSERVABLES.md) · [独立参考数据](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

[平滑中心与角点怎样改变周长](HYSING-SMOOTHED-CONTOUR-LENGTH.md)

[左右不对称能解释多少气泡形状误差？](HYSING-TERMINAL-REFLECTION.md)
