# SUBOFF AFF-1：TensorFVM 与 OpenFOAM 12 的同网格对照

2026-12-15 · 稳态、零攻角、无附体。这里测量的是**相同网格、相同设置下两个求解流程的差异**，不是海试或实验精度认证。原场与算例归档保存在计算服务器。无需外部软件的版本见[独立 C++ 求解器与案例](standalone.md)。

## 1. 可选共享库后端

- [tensorFvmSteady.C](../../backends/foundation12/tensorFvmSteady.C) 是可选 GPL-3.0-or-later C++ 后端。它使用本机 Foundation 12-86e126a7bc4d 的有限体积、物性、线性求解器、湍流、壁面和力积分库，自行组装动量和压力方程、驱动外迭代。不调用 `foamRun`，不加载 `incompressibleFluid` 模块。共享数值库意味着这不是独立离散方法的交叉验证。基准端才是 `foamRun -solver incompressibleFluid`（solver 由 controlDict 指定）。

沿用[工况和来源限制](grid-study/README.md)：L=1、U∞=1、ρ=1，Re=13,218,056.81，迎流面积 0.010681729202398342，运动学压力出口为零，壁面 Cp=2p。全湍流 k-ω SST、入口 I=0.5%、长度尺度 0.05L，U 用 bounded Gauss linearUpwindV 与 cellLimited 梯度，k/ω 用一阶迎风，Gauss linear 扩散和法向梯度限幅 0.5。壁面为 noSlip、kqRWallFunction、blended omegaWallFunction 和 nutUSpaldingWallFunction。未加入转捩触发。

C++ 使用松弛后的动量矩阵构造 rAU 和 rAtU=1/max(A−H1,0.1A)，从 HbyA 构造面通量并加入两种迁移率之差的修正。每步 1 次压力求解和 2 次非正交校正；末次方程的完整通量更新 φ，再以 0.3 松弛 p 并重算 U。U、k、ω 方程松弛 0.5。线性求解 p 用 GAMG/GaussSeidel，U/k/ω 用 smoothSolver/symGaussSeidel。只支持本项目固定网格、无附加源项、定压出口工况。

## 2. 共享库结果

TensorFVM 全程从 0 的均匀速度和初始湍流量起算，不读参考流场。参考端 l4 在 100 步重启；l6 从 100 继续到 500，再在独立副本继续至 800。串并行划分及重启舍入可能造成差异。下表均为末步、各项相对参考值的绝对百分差。

| 算例 | 单元数 | 步数 | TensorFVM 进程 | OpenFOAM Cd | TensorFVM Cd | 总 Cd 差 | 压差阻力差 | 黏性阻力差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| l4 | 39,875 | 500 | 1 | 0.148365427968 | 0.148365427968 | 输出精度内相同 | 同左 | 同左 |
| l4 CLI 全流程 | 39,875 | 500 | 2 | 0.148365427968 | 0.148365427959 | 6.20e−9% | 1.32e−8% | 4.15e−10% |
| l6 | 253,335 | 800 | 8 | 0.093240709992 | 0.093240700457 | 0.00001023% | 0.00002551% | 0.00001679% |
| 原始网格 | 382,279 | 900 | 8 | 0.091811951262 | 0.091811920951 | 0.00003301% | 0.00017366% | 0.00000794% |

原始网格参考端先串行 100 步再用 8 进程续算，TensorFVM 用 8 进程一次完成。21,908 个壁面 Cp 相对 L₂ 差 0.00003423%，所有场中最大的是 νt（0.000951%）；压力合力重新积分最大差 1.69e−16。最大 y⁺ 为 369.39。与暂用参考相比，原始网格约 86.17 N（−1.406%）；l6 的 Cd 比原始网格大 1.556%，远高于求解流程差异，后续物理精度应优先排查尾部网格与壁面处理。

l6 的压力与黏性分量分别为 0.014474495101 与 0.078766205357，参考值为 0.014474491408 与 0.078766218584。用所有 19,196 个壁面各自的 p 和有向面积向量重新计算压力合力，TensorFVM 三分量的最大绝对差为 8.77e−17。最近 200 步总、压力、黏性阻力相对极差分别为 0.00171%、0.00313%、0.00163%。最近 20 步各主方程最大初始残差 6.00e−8，局部连续性 1.25e−11，全局绝对值 1.31e−12；末步逐单元最大 |div φ| 为 1.65e−4，不能与体积加权的局部连续性数值混用。

| l6 终场 | 相对 L₂ 差 | 最大绝对差 |
|---|---:|---:|
| U（3 分量） | 0.00001013% | 1.73e−6 |
| p | 0.00001094% | 1.40e−7 |
| k | 0.00026416% | 1.33e−7 |
| ω | 0.00006412% | 0.01124 |
| νt | 0.00102104% | 1.22e−7 |
| φ（774,795 个内部面） | 0.000000206% | 3.43e−9 |
| 壁面 Cp | 0.00001384% | 2.31e−7 |
| 壁面 y⁺ | 0.00007176% | 0.00134 |

各场按相同拓扑次序算 100‖x−xref‖₂/‖xref‖₂，不做体积加权或基于零点的逐点百分比。[共享库后端云图](standalone-evidence/foundation12/wall-comparison.png)是实际面元投影，无外插光顺。[核验记录](standalone-evidence/foundation12/parity.json)保留分项数据。Cp 最大绝对差在 x/L≈0.884；前、中、尾段的面积加权平均绝对差分别为 1.57e−9、2.79e−9、2.90e−8（分界 0.25、0.75）。y⁺ 最大值 999.36 在 x/L≈0.986。

**为什么不能宣布实验达标：** l4 即使两者相同，Cd 比暂用参考高约 59%。l6 以 L=4.356 m、D=0.508 m、U∞=3.046 m/s、ρ=998.2 kg/m³ 折算约 87.51 N，相对暂用 87.4 N 高 0.129%。但 l6 有 616 个面缺层，占面积 3.153%，扩展网格检查未通过；参考阻力来源、同雷诺数 Cp 测点、转捩与网格敏感性也尚未闭环。Re=12M 测点不得混作 13.218M 的实验误差。

## 3. 验收规则与复跑

[比较器](../../src/tensorfvm/foundation_suboff.py) 核对 15 个输入文件 SHA256、Foundation 构建号、完整日志、终止步、力分量和及相同拓扑下的场长度。双方均须通过原有 200 步力稳定性与 20 步初始残差、连续性检查。三项阻力和八项终场的误差须分别严格小于 3%，任何失败均不能合格。只有 `shared_library_parity_passed` 表示共享库对照通过，`native_python_verified` 和 `physical_benchmark_passed` 始终为 false。

这是历史对照，和 [standalone](standalone.md) 不同。独立 Python 紧凑格式曾在 L4、L6 上试算但未收敛，不计作通过，也不是此处的公开命令。该可选后端仅用于已有完整、可信的参考归档；仓库不附大型网格、时间目录或参考软件。

在已加载 Foundation 12 和对应 MPI 环境的终端，从仓库根目录运行。将示例路径替换为本机的完整 ASCII 归档与新的输出目录。默认串行；使用 MPI 时可另加 `--ranks 8`。

```bash
python scripts/run_foundation_suboff.py --reference /data/reference-l6 \
  --case /data/compare-l6 --wall-report
python scripts/run_foundation_suboff.py --audit-only --reference /data/reference-l6 \
  --case /data/compare-l6 --wall-report
```

输出含 `parity.json`、`wall-comparison.csv.gz` 与 `wall-comparison.png`。后两项需 Matplotlib。复用归档时会更新这三项，不改参考算例。

![Foundation 12 共享库后端的 L6 面元对照](standalone-evidence/foundation12/wall-comparison.png)
