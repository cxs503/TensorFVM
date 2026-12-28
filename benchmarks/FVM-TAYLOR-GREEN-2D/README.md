# FVM-TAYLOR-GREEN-2D — Taylor-Green 涡衰减（二维周期）

> 本文件由 `make_readme.py` 从 `case.json` / `spec.json` / `result.json` /
> `metrics.json` / `verdict.json` / `audit.json` **自动生成**，文中所有数字均来自
> 这些机器写出的工件，零手抄。重生成命令见文末「复现命令」。

## 1. 案例与问题

**物理**：单模态 Taylor–Green 涡（Taylor & Green, 1937）在二维双向周期盒
`[0, 2pi] x [0, 2pi]`（z 向均匀拉伸 4 层）中的衰减。这是
**无外力、不可压缩、非线性** Navier–Stokes 方程的**精确解**：

```
u = A cos(x) sin(y) exp(-2 nu t)
v = -A sin(x) cos(y) exp(-2 nu t)
w = 0
p = -(A^2/4)(cos 2x + cos 2y) exp(-4 nu t)      (rho = 1)
E(t) = rho * Lz * A^2 * pi^2 * exp(-4 nu t)
```

**为什么是锐利的算例**：衰减率**只由粘性决定**（`-d ln E/dt = 4 nu`），没有任何
待拟合量；压力场由非线性对流平衡唯一确定；交错（MAC）采样在 `dx = dy` 时**离散
无散**到机器精度，因此初值无需投影——初值散度非零就说明采样错了，而不是求解器错了。
本算例同时检验：空间/时间精度、动能衰减率、速度场 L2 误差、离散无散守恒。

**求解器**：`tensorfvm.periodic_mac.PeriodicMACSolver (periodic MAC dual-control-volume, FFT pressure projection)`（周期 MAC 对偶控制体 + FFT 压力投影），
参考模块 `tensorfvm.verification.taylor_green_mac`。

## 2. 参数表

| 参数 | 取值 | 单位 |
|---|---|---|
| A | 1.0 | m/s |
| nu | 0.05 | m^2/s |
| rho | 1.0 | kg/m^3 |
| grid | 64x64 (ladder 32/64/128) | - |
| t_end | 1.0 | s |
| domain | [0,2pi]x[0,2pi] | - |
| nz | 4 | - |
| time_step_s | 0.01 | s |

网格阶梯（ladder）：64x64 (ladder 32/64/128)；主判据网格 64x64x4。

## 3. 参考值表（含出处）

| 量 | 参考值 | 单位 | 出处 | 定位式 |
|---|---|---|---|---|
| 动能比 E(1)/E(0) | 0.818731 | 无量纲 | Taylor & Green (1937); exact solution | E(t)=rho*Lz*A^2*pi^2*exp(-4 nu t); E(1)/E(0)=exp(-4*0.05*1) |
| 对数衰减率 -d ln E/dt | 0.2 | 1/s | Taylor & Green (1937); exact solution | rate = 4 nu = 4*0.05 |

精确值（供核对）：`exp(-4 x 0.05 x 1) = 0.8187307530779818`；案例参考值
0.818731 是其 6 位小数取整，舍入偏差 2.469e-07，
比容差小 5 个数量级，可忽略。衰减率 `4 x 0.05 = 0.2` 为精确值。

## 4. 容差与判定准则

案例声明容差 `rel_tol = 0.02`（作用量：kinetic energy ratio E(t)/E(0) at t=1）。
`spec.json` 把该容差展开为可机器判定的准则（阈值取自案例声明，非事后调整）：

| 准则 | 指标 | 判据 | 实测 | 结论 |
|---|---|---|---|---|
| energy_ratio_relative_error | kinetic_energy_ratio_relative_error | <= 0.02 dimensionless | 1.602811e-04 | ✅ PASS |
| decay_rate_relative_error | logarithmic_energy_decay_rate_relative_error | <= 0.02 dimensionless | 8.028493e-04 | ✅ PASS |
| velocity_relative_l2 | velocity_relative_l2 | <= 0.02 dimensionless | 8.028816e-05 | ✅ PASS |
| max_divergence_1_s | max_divergence_1_s | <= 1.0000e-10 1/s | 1.443290e-15 | ✅ PASS |

全部准则：**passed**（4/4 通过）。

## 5. ref vs got 对照表

| 量 | ref（精确/案例参考） | got（求解器实测） | 相对误差 | 是否 < 3% | 判定 |
|---|---|---|---|---|---|
| 动能比 E(1)/E(0)（无量纲） | 0.818731 | 0.818862227 | 0.0160 % | 是 | ✅ PASS |
| 对数衰减率（1/s） | 0.2 | 0.199839 | 0.0803 % | 是 | ✅ PASS |
| 速度相对 L2 误差（无量纲） | 0（精确场） | 8.028816e-05 | 0.0080 % | 是 | ✅ PASS |
| 压力相对 L2 误差（无量纲，去均值） | 0（精确场） | 0.00124974 | 0.1250 % | 是 | ✅ PASS |
| 离散散度最大值（1/s） | 0（机器精度） | 1.4433e-15 | - | - | ✅ PASS |

结论：**所有关键量的相对误差均 < 3%**（实际最差一项为动能比 0.0160 %），
且全部远低于案例声明的 2.0000 % 容差。

## 6. 收敛性与敏感性

**（a）空间收敛（网格阶梯，t_end = 1.0 s, dt = 0.01 s）**

| n | dx | 步数 | 速度相对 L2 | E(1)/E(0) | 动能比相对误差 | 衰减率 (1/s) | 速率相对误差 |
|---|---|---|---|---|---|---|---|
| 32 | 0.196350 m | 100 | 3.2091e-04 | 0.819256310 | 0.0642 % | 0.199358 | 0.3209 % |
| 64 | 0.098175 m | 100 | 8.0288e-05 | 0.818862227 | 0.0161 % | 0.199839 | 0.0803 % |
| 128 | 0.049087 m | 100 | 2.0070e-05 | 0.818763617 | 0.0040 % | 0.199960 | 0.0201 % |

速度 L2 误差每加密一倍约降为 1/4（二阶格式），动能比误差同阶下降；离散散度始终处于
机器舍入量级。

**（b）时间步敏感性（n = 32，nu = 0.05；信息性，不参与判定）**

| dt (s) | 步数 | E(1)/E(0) | 动能比相对误差 | 衰减率 (1/s) | 速度相对 L2 |
|---|---|---|---|---|---|
| 0.02 | 50 | 0.819256269 | 0.0642 % | 0.199358 | 3.2088e-04 |
| 0.01 | 100 | 0.819256310 | 0.0642 % | 0.199358 | 3.2091e-04 |
| 0.005 | 200 | 0.819256320 | 0.0642 % | 0.199358 | 3.2091e-04 |

时间步减半/加倍时动能比与衰减率在求解器精度内不变 → 该算例的误差由**空间**离散控制，
不是时间离散控制。该扫描只回答「结论是否随 dt 改变」这一趋势问题，故在粗网格
n = 32 上进行（信息性，不参与验收判定），以把整个案例的单核
运行时间控制在两分钟内。

**（c）物理敏感性（n = 32, dt = 0.01 s；信息性，不参与判定）**

| nu (m^2/s) | 精确速率 4 nu (1/s) | 实测速率 (1/s) | 速率相对误差 | E(1)/E(0) | 动能比相对误差 |
|---|---|---|---|---|---|
| 0.025 | 0.100000 | 0.099679 | 0.3209 % | 0.905127792 | 0.0321 % |
| 0.05 | 0.200000 | 0.199358 | 0.3209 % | 0.819256310 | 0.0642 % |
| 0.1 | 0.400000 | 0.398717 | 0.3208 % | 0.671180835 | 0.1284 % |

实测衰减率随 nu **线性**跟随 4 nu，且相对偏差在各 nu 下相同（同一个空间采样偏差），
证明衰减确实**只由粘性决定**、没有隐藏的拟合量。

## 7. 复现命令

```bash
cd <repo root>
PYTHONPATH=src python3 benchmarks/FVM-TAYLOR-GREEN-2D/run.py --output benchmarks/FVM-TAYLOR-GREEN-2D
```

（`run.py` 一次完成：网格阶梯 + dt/nu 敏感性扫描 + 写 `metrics.json` / `result.json` +
两幅图；验收不通过时退出码为 1，`--allow-fail` 可关闭该行为。）

* 本次运行的墙钟时长：**88.1 s**
  （单线程 CPU；实现版本 `a2c936181679`）
* 重新生成本 README：`PYTHONPATH=src python3 benchmarks/FVM-TAYLOR-GREEN-2D/make_readme.py`

## 8. 工件路径

| 文件 | 路径 | sha256（前 16） | 字节 |
|---|---|---|---|
| metrics.json | benchmarks/FVM-TAYLOR-GREEN-2D/metrics.json | 4058498fd9fdda4d | 13889 |
| tgv-field.png | benchmarks/FVM-TAYLOR-GREEN-2D/tgv-field.png | 34de69c186220a22 | 56994 |
| tgv-energy-decay.png | benchmarks/FVM-TAYLOR-GREEN-2D/tgv-energy-decay.png | d3229709f8693aba | 61305 |
| 结果记录 | benchmarks/FVM-TAYLOR-GREEN-2D/result.json | - | - |
| 原始测量 | benchmarks/FVM-TAYLOR-GREEN-2D/metrics.json | - | - |
| 案例落库判定 | benchmarks/FVM-TAYLOR-GREEN-2D/verdict.json | - | - |
| 独立复核 | benchmarks/FVM-TAYLOR-GREEN-2D/audit.json | - | - |
| 案例规格 | benchmarks/FVM-TAYLOR-GREEN-2D/case.json | - | - |
| 合同 | benchmarks/FVM-TAYLOR-GREEN-2D/spec.json | - | - |

**云图**：`benchmarks/FVM-TAYLOR-GREEN-2D/tgv-field.png`（t = 1.0 s 时
数值 u(x-face) 与精确 u 的并排云图）
**曲线**：`benchmarks/FVM-TAYLOR-GREEN-2D/tgv-energy-decay.png`（求解器 E(t)/E(0) 与精确
`exp(-4 nu t)` 的对比曲线）

## 9. 局限与注意事项

1. **二维、z 向均匀**：z 方向只有 4 层且解与 z 无关，`w` 恒为 0；
   本算例不检验三维效应。
2. **单模态、无边界层**：不含固壁、入口/出口或湍流模型，只检验周期性无粘-低 Re 衰减。
3. **参考值可解析但非实验值**：判据是 Taylor–Green (1937) 精确解，不是试验数据；
   因此它能抓离散与建模错误，不能替代实船/实机试验验证。
4. **案例参考值取整**：案例给的是 6 位小数取整值（偏差 2.469e-07），
   本算例同时对**精确值**与**案例值**报错，两者都在容差内。
5. **`suggested_command` 不是真 CLI**：`python -m tensorfvm.verification.taylor_green_mac --nx 64 --ny 64 --nu 0.05 --t-end 1.0 --output metrics.json` 中的模块没有
   `__main__` 入口，实际一键入口是 `run.py`（配置完全一致）。
6. **需要 `PYTHONPATH=src`**：本仓未做 editable 安装时，裸 `python -c "import tensorfvm"`
   会落到其它工作树的已安装版本。
7. **单线程墙钟**：上表时长为单核 CPU 观测值，随机器负载浮动。

## 10. 机器可读记录

* 合同：`spec.json`（TensorBench 契约：benchmark / workload / metrics / acceptance.criteria）
* 结果：`result.json`（符合 `TensorBench/schemas/benchmark-result.schema.json`，
  schema 校验状态 `passed`；正确性 `passed`；
  可复现性 `passed`）
* 落库判定：`verdict.json`（PASS：PASS Taylor-Green 2D vortex decay: n=64 kinetic-energy ratio E(1)/E(0)=0.818862 vs exact 0.818731 (rel err 0.016% < 2%), decay rate 0.19984 vs 0.2 (0.080%), velocity L2 0.008%）
* 独立复核：`audit.json`（mission 31525 复核 mission 31517，
  判定 **PASS**；复核结论见 `ref_check` / `tamper_check` / `convergence_check` 字段）

### 溯源

* 落库判定（上一轮 mission 31517，round 1）：
  `cd /root/tp-agent/work/m31517 && PYTHONPATH=src python3 benchmarks/FVM-TAYLOR-GREEN-2D/run.py`
* 独立复核（上一轮审计）：`docs/m31525/audit-report.md`
