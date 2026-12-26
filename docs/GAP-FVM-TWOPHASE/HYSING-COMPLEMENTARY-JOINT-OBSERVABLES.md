# 同一时刻的气泡速度、形心与圆度能同时落入三组独立参考范围吗？

Hysing 工况二，在 1 × 2 m 的槽内放入直径 0.5 m 的气泡。液气密度 1000 与 1 kg/m³，动力黏度 10 与 0.1 Pa·s，重力加速度 0.98 m/s²，界面张力 1.96 N/m。所有网格使用互补分裂通量、RT0 毛细力、已解析曲率供体和 Youngs 输运，从静止推进至 3 s。

在 0.01–3 s 逐时比较三个观测量。每个量的范围取同一物理时刻 TP2D、FreeLIFE、MooNMD 三个值中的最小值至最大值，边界计作在范围内。用所有轨迹的原生时间节点建立分段线性表示，再在求解器与各参考的交点处切开。每一小段内三个量各自的范围归属恒定，可用物理段长累加各类时间。三项分别落入三个区间时，最接近的参考组可以不同。此范围反映三组公开计算的数值离散度，窗口占比应与绝对误差一同阅读。

| 每直径格数 | 速度在范围外 (s) | 形心在范围外 (s) | 圆度在范围外 (s) | 三项同时在范围内 (s) | 占总时长 |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.82783 | 2.38983 | 2.99000 | 0.000000 | 0.0000% |
| 16 | 1.82329 | 2.92738 | 2.99000 | 0.000000 | 0.0000% |
| 24 | 1.22157 | 2.93011 | 2.94646 | 0.000000 | 0.0000% |
| 32 | 1.44021 | 2.46023 | 2.91518 | 0.000000 | 0.0000% |

三个范围外时长可能重叠。记录按速度、形心、圆度分别赋二进制位 1、2、4；例如索引 5 表示速度和圆度在范围外且形心在内。八组时长之和必须等于 2.99 s。逐物理量另以独立的有符号区间积分检查边际时长，允许差 10⁻¹⁰ s。

## 复算

```sh
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git clone https://github.com/rmuenste/ff-angular.git ff-angular
git -C ff-angular checkout 903fd64b8de00a7562dc1d133909eae82ab6fbbb
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_hysing_joint_observables.py ff-angular/src/assets/files/bubble2 "$d"/case2_complementary_split_{8,16,24,32}_history.json > /tmp/joint.json
diff -u "$d/case2_complementary_joint_observables.json" /tmp/joint.json
python -m pytest -q tests/test_hysing_joint_observables.py
```

两次读取原始归档与外部文件所得结果一致。解析回归包括不同观测量先后越界、整段与某参考相等、同时高于或低于全部参考。

[八种同时归属与外部参考摘要](artifacts/leg_hysing/case2_complementary_joint_observables.json) · [四网格速度和裙部绝对误差](HYSING-COMPLEMENTARY-SPLIT-16.md)

[终态圆度中的面积选择与网格观测误差](HYSING-TERMINAL-AREA-BASIS.md)
