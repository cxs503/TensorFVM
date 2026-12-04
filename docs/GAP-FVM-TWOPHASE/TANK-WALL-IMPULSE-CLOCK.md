# 两套单位描述相同的壁面力，积分冲量为何有差别？

取宽 W=1 m、高 H=2 m 的二维矩形槽，按单位出平面厚度计力。给定压力 p(y,t)=17−3t+(2+3t²)y，其中 y 和 t 分别以 m 和 s 代入，结果为 Pa。求 0 至 1 s 内流体对整槽壁面的竖向压力冲量。计算使用 8×12 个单元中心压力，以两排相邻单元作线性外推。

```text
y=H   ↑  上壁向上的力 W p(H,t)
      │  压力随高度线性增加
y=0   ↓  下壁向下的力 W p(0,t)
```

解析竖向合力为 W[p(H,t)−p(0,t)]=4+6t² N/m，解析冲量为 6 N·s/m。均匀空间项 17−3t 在上下壁相减时抵消。一套计算使用 SI 单位，另一套取长度 0.5 m、速度 0.7 m/s、密度 1000 kg/m³，力的换算因子为压力单位与长度单位的乘积，即 245 N/m。两套时钟在起点和终点一致。将 1 s 分成 n 步时，第一套步长为 1/n s；第二套交替使用 0.5/n、1.5/n s。

对每段长 h 的线性插值作梯形求积，二次项 6t² 带来的冲量偏差为 h³。均匀和交替步长的全程偏差分别为 1/n² 与 1.75/n² N·s/m。计算程序逐点核对物理力，再分别在各自的节点和两套节点的并集上积分。

| 步数 | 均匀时钟冲量 (N·s/m) | 交替时钟冲量 (N·s/m) | 均匀减交替 (N·s/m) |
|---:|---:|---:|---:|
| 4 | 6.062500000 | 6.109375000 | -0.046875000 |
| 8 | 6.015625000 | 6.027343750 | -0.011718750 |
| 16 | 6.003906250 | 6.006835938 | -0.002929688 |
| 32 | 6.000976562 | 6.001708984 | -0.000732422 |

## 复算练习

先算四步情形：均匀时钟误差为 1/16，交替时钟误差为 1.75/16，两次冲量相差 −0.046875 N·s/m。把步数加倍，预测误差比，再从表中核对。若只看到两套时钟的冲量差，能否仅凭这一差值判断压力单位换算有误？逐节点与解析力比较，可将这两个问题分开检验。

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_wall_impulse_reference.py > /tmp/control.json
diff -u docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing/analytic_wall_impulse_clock.json /tmp/control.json
python -m pytest -q tests/test_hysing_wall_impulse_clock.py
```

[四组原始结果](artifacts/leg_hysing/analytic_wall_impulse_clock.json) · [16 格气泡的密集压力采样](HYSING-DENSE-PRESSURE-SAMPLING-16.md)
