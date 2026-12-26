# 左右不对称能解释多少气泡形状误差？

Hysing 工况二的槽宽 1 m、高 2 m，初始直径 0.5 m 的气泡位于横向中央，两侧边界条件相同。取互补分裂通量、RT0 毛细力的四个已归档计算，在 3 s 比较气相体积分数。独立参考使用 TP2D、FreeLIFE、MooNMD 发布的终态轮廓，将每份轮廓与求解器的同一网格求交，获得各单元的气相面积占比。三个参考分别评分。

```text
x=0 左壁              x=0.5 m 中线               x=1 m 右壁
   │   单元 A                ┆            镜像单元 B   │
   │   e(A)                  ┆                e(B)    │
   └─────────────────────────┴────────────────────────┘
```

令 e 为求解器减参考的气相分数，R 为左右反射。对称分量为 (e+Re)/2，反对称分量为 (e−Re)/2。用单元面积乘各项的平方再求和，单位为 m²。镜像单元成对抵消交叉项，因此两种分量的平方积分相加等于总误差。还可以只对求解器的终态场做镜像平均，保留原参考，直接计算处理后的误差。这个对照只改变终态观测，不能预言采用对称边界重新求解后的轨迹。

| 每直径格数 | 参考 | 总平方误差 (m²) | 反对称误差占比 | 只对求解器镜像平均后的平方误差 (m²) |
|---:|---|---:|---:|---:|
| 8 | TP2D | 0.03972048 | 0.0000% | 0.03972048 |
| 8 | FreeLIFE | 0.04119011 | 0.0292% | 0.04119009 |
| 8 | MooNMD | 0.0392271 | 0.0000% | 0.0392271 |
| 16 | TP2D | 0.005764206 | 0.0486% | 0.005761476 |
| 16 | FreeLIFE | 0.008645446 | 0.6855% | 0.008644683 |
| 16 | MooNMD | 0.005468478 | 0.0527% | 0.005465594 |
| 24 | TP2D | 0.006179613 | 10.6533% | 0.005521423 |
| 24 | FreeLIFE | 0.009630296 | 8.3584% | 0.008923959 |
| 24 | MooNMD | 0.004654333 | 14.0852% | 0.003998763 |
| 32 | TP2D | 0.002743248 | 5.1255% | 0.002602889 |
| 32 | FreeLIFE | 0.007035216 | 5.0696% | 0.006904002 |
| 32 | MooNMD | 0.002724366 | 5.1677% | 0.00258358 |

在这 12 组对照中，反对称分量占总平方误差的 0.0000% 至 14.0852%。直接用求解器误差减去反对称误差，得到的是求解器与参考同时镜像平均的结果。只平均求解器时，还需计入独立参考本身的反对称分量。

## 复现回归

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_terminal_reflection.py ff-angular/src/assets/files/bubble2 "$d"/case2_complementary_split_{8,16,24,32}_history.json >/tmp/reflection.json
diff -u "$d/case2_terminal_reflection.json" /tmp/reflection.json
python -m pytest -q tests/test_hysing_terminal_reflection.py
```

回归包括求解器与参考具有相同左右偏差、具有相反左右偏差的两个解析算例。四网格的后处理独立执行两次并逐字节比较，同时核对每份求解器轨迹对应的参考文件摘要。

[四网格逐项数值及输入摘要](artifacts/leg_hysing/case2_terminal_reflection.json) · [三组原始外部轮廓](https://github.com/rmuenste/ff-angular/tree/903fd64b8de00a7562dc1d133909eae82ab6fbbb/src/assets/files/bubble2)

[气泡的高度分布与参考相差多少毫米？](HYSING-PROJECTED-TRANSPORT-DISTANCE.md)
