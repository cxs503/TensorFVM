# SUBOFF AFF-1：不用 OpenFOAM 的独立求解与交叉验证

2026-12-15 · 稳态、不可压、零攻角、裸艇，固定工况，Linux x86-64 CPU。
从 [run_standalone_suboff.py](../../scripts/run_standalone_suboff.py) 启动，默认不需要 OpenFOAM 程序、库、网格、配置或流场。历史[共享库后端](foundation12-parity.md)和 Python compact-simplec 仍可独立使用；本页成绩不归于它们、GPU 或通用工业求解器。

**结果速览**：L6 在相同网格上的总阻力差为 0.000133%，最细自生成网格的换算阻力为 86.262 N，两档最细网格的压差阻力仍相差 4.01%。图中按面元着色，不做平滑；所有表中算例名可打开对应 JSON。

![192,000 单元原生网格的压力、轴向黏性牵引及 y⁺](standalone-evidence/extra-fine/wall.png)

## 1. 替换的范围

| 环节 | 当前执行者 | 验证办法 |
|---|---|---|
| 外形、布网 | [本地母线](../../src/tensorfvm/suboff_geometry.py)、[三维 O 网格](../../src/tensorfvm/standalone_mesh.py) | 首尾收极，周向闭合；默认 96×16×42，全周，无对称缩放 |
| 几何和壁距 | 多边形投影面积矩、面锥体积与一阶矩；最近面心和近壁两层三角片修正 | 检查多面体闭合、正体积、正投影、连通性和四类边界；不读 C、Vc 或壁距场 |
| 速度、压力和面通量 | [原生 SIMPLEC](../../backends/standalone/flow.hpp) | 压力方程 1 次预测及 2 次非正交校正，以最后一次面通量检查守恒 |
| 线性求解 | [输运双向 Gauss–Seidel、压力聚合多重网格预条件 CG](../../backends/standalone/linear.hpp) | 重新计算线性残差，另做离散已知解测试；并非调用 GAMG |
| 湍流和壁面 | k-ω SST、混合 ω 和近壁产生项、Spalding 摩擦速度迭代 | 同网格逐自由度比较 k、ω、νt、y⁺，单独检查黏性阻力 |
| 力、记录和图 | [C++ 原场与历史](../../backends/standalone/steady.cpp)、[NumPy 重积分](../../src/tensorfvm/standalone_audit.py)、[逐面成图](../../scripts/report_standalone_suboff.py) | 从保存的 U、p、νt,w 和网格重建受限梯度，核对压力和黏性两项，不拟合 Cd |

只有显式给出 `--topology` 时，才从外部 ASCII 算例读取 points / faces / owner / neighbour / boundary 五个静态文件，重算所有几何量并写入相同 TFVM1 格式。只有显式给出 `--reference` 时，才在求解结束后读取归档结果、日志及设置；不把它传给求解器。两项都是可选的文件读取，不启动 OpenFOAM。未删除、禁用或更改机器上的其他软件。

## 2. 计算和验收条件

沿用[既有条件](grid-study/README.md)：L、U∞、ρ 均无量纲化为 1，ReL=13,218,056.809580836，迎流面积 0.010681729202398342；入口和远场速度 (1,0,0)，出口 p=0，壁面无滑移、压力零法向梯度。初始 k=3.75×10⁻⁵，ω=0.22360679775。全湍流，不施加显式转捩。U 用受限 Gauss 梯度和有界 linearUpwindV，k 和 ω 用有界迎风，扩散法向非正交修正限幅 0.5。动量和两条湍流方程松弛 0.5，压力松弛 0.3。各算例冷启动，续算验证另列。

- 三项阻力分别检查末 200 步：极差/均值绝对值 ≤0.2%，前后两半均值差/均值绝对值 ≤0.1%。末 20 步 U、p、k、ω 归一化初始残差均 ≤10⁻⁵，Σ|净通量|/ΣV ≤10⁻⁷，|Σ净通量|/ΣV ≤10⁻⁹。U 采用分量合计的 L1 归一化，非参考软件的逐分量残差。局部最大散度另报，不把整体守恒等同于所有单元的散度为零。
- 压力分量为 Σ(2p Sₓ)/Aref，黏性分量由全偏应力投影积分，二者重算差须分别 ≤10⁻⁹。Cvisc_x 是轴向黏性牵引除以动压，不是纯切向摩擦系数。图使用真实面值，无插值平滑。
- 同网格核验另要求：归档参考也收敛，步数、网格 SHA-256 一致，边界、物性、初值和离散格式与[归档输入](grid-study/original-382k/evidence/case-input)逐字节一致。总量、两项分量各自的绝对百分差和 8 项场的非加权相对 L₂ 差均须严格小于 3%。场差不是逐点百分差。比较 φ 仅使用内部面，壁面 Cp=2p。

## 3. 复跑

仓库根目录启动，使用已有 Python 项目依赖、NumPy、SciPy，成图另需 Matplotlib。需 g++ 支持 C++17、OpenMP；求解内核本身不链接 Python、Torch、OpenFOAM 或外部线性求解库。编译使用本机指令集，跨机器请重编译。下例在可写的 /data 下新建目录。如使用其他路径，请修改 D；不要覆盖已有算例。需要配置好项目依赖和 benchmark 可选依赖的 Python 环境。

```bash
D=/data/suboff-replay
mkdir -p "$D"
PY="$(command -v python)"
export TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" scripts/run_standalone_suboff.py --output "$D/new-default"
ldd "$D/new-default/steady"
"$PY" scripts/run_standalone_suboff.py --output "$D/new-medium" --shape 128 16 46
"$PY" scripts/run_standalone_suboff.py --output "$D/new-fine" --shape 160 20 48 --steps 1100
"$PY" scripts/run_standalone_suboff.py --output "$D/new-xfine" --shape 192 20 50 --steps 940
"$PY" scripts/report_standalone_suboff.py --run "$D/new-fine"
"$PY" scripts/run_standalone_suboff.py --output "$D/new-resume" --resume "$D/new-default" --steps 740
"$PY" scripts/run_standalone_suboff.py --output "$D/new-resume" --audit-only
```

固定拓扑的可选复核，不需要安装参考软件，需另备对应 ASCII 归档，包含网格、设置、日志、力历史与终场。仓库提供核验摘要与图，原始网格及大场文件未提交。去掉 `--reference` 即只求解、不读对照结果。

```bash
R=/data/suboff-reference/openfoam
B=/data/suboff-reference
"$PY" scripts/run_standalone_suboff.py --output "$D/new-l4" --steps 500 \
  --topology "$R/coarse-l4-100" --reference "$R/coarse-l4-100"
"$PY" scripts/run_standalone_suboff.py --output "$D/new-l6" --steps 800 --threads 5 \
  --topology "$B/reference-l6" --reference "$B/reference-l6"
"$PY" scripts/report_standalone_suboff.py --run "$D/new-l6" --reference "$B/reference-l6"
```

- `run.json` 记录编译选项、源码与二进制指纹、网格来源和 Re。默认结果在 `audit.json`，指定参考时在 `comparison.json`。退出码 0 仅表示本次请求的数值检查通过，未达门槛返回 2，异常非零。`physical_validation_passed` 始终为 false。
- `solution/history.csv` 每步刷新；`solution/state.bin` 每 100 步和末步原子替换，保存完整 U/p/k/ω/νt、φ、壁面黏度和 y⁺。`--resume` 复制快照并截取已提交的历史前缀，步数参数为绝对终点；分段计时重新开始。层次聚合会重新生成，不保证续算逐位相同。仅使用可信、同机、同网格、同内核快照。
- `solution/wall.csv.gz` 是逐面数据；成图命令产生 `wall.png`、`history.png`，先重建网格核验 SHA-256，再复算审计。展示只用可见半边，力积分使用全部壁面。

## 4. 代码验证和计算记录

```bash
"$PY" -m pytest -q -p no:cacheprovider \
  tests/test_native_{simple3d,viscous3d,sst3d,rans3d,collocated3d}.py \
  tests/test_openfoam_{polymesh,history,parallel_runner}.py \
  tests/test_simplec_mobility.py tests/test_foundation_suboff.py tests/test_standalone_suboff.py
g++ -Wall -Wextra -std=c++17 -O2 -fopenmp -I backends/standalone \
  tests/standalone_operators.cpp -o "$D/operators"
OMP_NUM_THREADS=2 "$D/operators" "$D/new-default/mesh.grid"
```

集成到上游 `5e49f59` 后按上式运行相关回归，123 项通过，1 条 SciPy SparseEfficiencyWarning；非全仓测试。使用本次提交的审计代码从原场重算六组指标并重建网格，核验值和网格 SHA-256 均与原记录一致。独立开发阶段另外包含未发布的 Python 试验路径，测试计数与本次不同。[算子测试](../../tests/standalone_operators.cpp)用面通量独立构造离散源项。在 3,456 / 39,875 / 64,512 / 253,335 单元网格，常量标量输运相对缺陷最大 1.43×10⁻¹⁶；压力已知解和变系数后再次求解，最大相对 L₂ 误差 8.16×10⁻¹⁰。这个测试检验组装、方向、粗层更新和线性求解，不是连续方程的空间收敛阶验证。

下文目录名是原始计算记录的标签，公开证据见本页各表中的链接。初次求解使用 `steady`（SHA-256 前缀 1fd3efc4e538），后补输入检查、续算以及 ω 监测排除固定行，内迭代停止准则和方程未改，最终编译的 `steady2` 与干净环境下 CLI 二进制相同（8665c92320b0）。首次 L6 和中网格的 ω 日志含固定行归一化，不直接对比参考残差；另用新内核从 L6 第 600 步、原生中网格第 700 步恢复检查，ω 监测仍通过。默认网格两次 700 步终场 SHA-256 相同（ee2609cf35c9）。L6 第 640 步两次 Cd 差 2.68×10⁻¹²；默认 700→740 步正常续算。旧二进制仅为本次记录保留。

原始大网格先用 `write_grid(path, topology(case))` 或 `write_grid(path, body_grid(...))` 写入 TFVM1，再独立启动内核。当前复跑使用第 3 节的命令即可。原始 `env -i` 冷启动使用精简环境和 /usr/bin:/bin，`ldd` 仅见标准系统库、libstdc++、libm、libgcc_s 和 libgomp。求解器不读参考力、不反推系数。没有改动旧基准或原始实验表。

## 5. 相同拓扑：独立数值实现的差异

比较已归档的 Foundation 12-86e126a7bc4d，同步至各自终点。两套网格均通过数值收敛、独立力积分和 11 项同网格门槛。

| 目录 | 单元 | 步 | 参考 Cd | 原生 Cd | Cd 差 | 压差阻力差 | 黏性阻力差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [clean-l4](standalone-evidence/l4/audit.json) | 39,875 | 500 | 0.148365427968 | 0.148365028890 | 0.0002690% | 0.0005805% | 0.00001123% |
| [l6-a](standalone-evidence/l6/audit.json) | 253,335 | 800 | 0.093240709992 | 0.093240585536 | 0.0001335% | 0.0003442% | 0.00009476% |

终场相对 L₂ 差，单位 %：

| 目录 | U | p | 壁面 Cp | k | ω | νt | φ | y⁺ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [clean-l4](standalone-evidence/l4/audit.json) | 0.000030836 | 0.00024645 | 0.00017269 | 0.0075671 | 0.0012232 | 0.020529 | 9.9476e-7 | 0.000020738 |
| [l6-a](standalone-evidence/l6/audit.json) | 0.000053930 | 0.000055205 | 0.000051622 | 0.00077403 | 0.00088727 | 0.012890 | 7.2046e-7 | 0.00018201 |

L6 的 19,196 个壁面中 Cp 最大绝对差 1.21×10⁻⁶。原生 Cp_drag=0.014474441589，Cv_drag=0.078766143947。末 200 步 Cd 相对极差 0.00312%，末步体积加权绝对散度 5.52×10⁻¹³，最大单元绝对散度 2.57×10⁻⁶。5 线程运行约 1,110 秒（同期有其他算例，不作性能比较）。

L4 自身 y⁺ 达 5,551，Cd 较项目暂用值高 59.3%，只能用于比对代码。L6 仍有局部缺层，最大 y⁺ 约 999。两套网格的一致性都不能证明实验准确性。历史 382,279 单元共享库结果不计入本次独立后端验证。

### L6 · 253,335 单元 · 800 步

[数值核验 JSON](standalone-evidence/l6/audit.json) · [收敛曲线原图](standalone-evidence/l6/history.png)

![L6 · 253,335 单元 · 800 步：壁面分布](standalone-evidence/l6/wall.png)

![L6 · 253,335 单元 · 800 步：阻力和残差](standalone-evidence/l6/history.png)

### L4 · 39,875 单元 · 500 步

[数值核验 JSON](standalone-evidence/l4/audit.json) · [收敛曲线原图](standalone-evidence/l4/history.png)

![L4 · 39,875 单元 · 500 步：壁面分布](standalone-evidence/l4/wall.png)

![L4 · 39,875 单元 · 500 步：阻力和残差](standalone-evidence/l4/history.png)

## 6. 不用任何外部网格或场：端到端计算

首层厚度固定 0.00018L，外边界偏移 3L，分辨率为轴向×周向×径向。四档均通过第 2 节数值收敛和重积分检查。F 按 ρ=998.2 kg/m³、U=3.046 m/s、D=0.508 m 换算，差值为相对项目暂用 87.4 N 的有符号百分差。

| 目录 | 分辨率 | 单元 | 步 | Cd | Cp_drag | Cv_drag | y⁺ | F (N) | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [clean](standalone-evidence/coarse/audit.json) | 96×16×42 | 64,512 | 700 | 0.093804546 | 0.010440026 | 0.083364520 | 3.05–61.30 | 88.042 | 0.734% |
| [body2-a](standalone-evidence/medium/audit.json) | 128×16×46 | 94,208 | 700 | 0.092497194 | 0.009090886 | 0.083406308 | 4.53–61.61 | 86.815 | -0.670% |
| [clean-fine](standalone-evidence/fine/audit.json) | 160×20×48 | 153,600 | 1100 | 0.092246501 | 0.008604742 | 0.083641759 | 2.24–62.08 | 86.579 | -0.939% |
| [xfine-resumed](standalone-evidence/extra-fine/audit.json) | 192×20×50 | 192,000 | 940 | 0.091907830 | 0.008259746 | 0.083648084 | 2.90–62.19 | 86.262 | -1.303% |

`clean-xfine` 在 937 步收到终止信号（退出 143），未当作完成结果。从第 900 步完整快照用 `--resume <原目录> --output <新目录> --steps 940` 接续，重算 901–937，重叠段 Cd 最大绝对差 9.51×10⁻¹⁰。没有用部分日志补齐最后三步。中档 `body2-a` 是直接调用内核的目录，原场和 CSV 直接在该目录中。

**网格敏感性仍存在。** 以 153,600 单元为分母，加密至 192,000 单元后 Cd 变化 −0.367%，黏性阻力 +0.00756%，但压差阻力 −4.009%。相对 L6 的参考软件结果，最细自生成网格总量 −1.430%，压差 −42.94%、黏性 +6.20%；分项明显抵消。这不是同网格代码误差。外边界、离散外形、近壁层和网格族同时不同，不能从这里判定哪一组分项准确。尚需分别控制周向、尾部和壁法向加密、远场位置及过渡处理，未证明渐近网格收敛。

[实验数据适用范围](../verification-suboff-reference/README.md)：阻力表原试验物性及不确定度不全，存在转捩触发条件差别；19 个 Cp 测点是另一 ReL=12×10⁶ 工况，未混入本次评分。不声称 3% 实验精度，也未用参考阻力调参。

### 自主网格 · 192,000 单元 · 940 步

[壁面分布原图（见页首）](standalone-evidence/extra-fine/wall.png) · [数值核验 JSON](standalone-evidence/extra-fine/audit.json)

![192,000 单元的阻力和残差](standalone-evidence/extra-fine/history.png)

### 自主网格 · 153,600 单元 · 1,100 步

[数值核验 JSON](standalone-evidence/fine/audit.json) · [收敛曲线原图](standalone-evidence/fine/history.png)

![自主网格 · 153,600 单元 · 1,100 步：壁面分布](standalone-evidence/fine/wall.png)

![自主网格 · 153,600 单元 · 1,100 步：阻力和残差](standalone-evidence/fine/history.png)

### 自主网格 · 94,208 单元 · 700 步

[数值核验 JSON](standalone-evidence/medium/audit.json) · [收敛曲线原图](standalone-evidence/medium/history.png)

![自主网格 · 94,208 单元 · 700 步：壁面分布](standalone-evidence/medium/wall.png)

![自主网格 · 94,208 单元 · 700 步：阻力和残差](standalone-evidence/medium/history.png)

### 自主网格 · 64,512 单元 · 700 步

[数值核验 JSON](standalone-evidence/coarse/audit.json) · [收敛曲线原图](standalone-evidence/coarse/history.png)

![自主网格 · 64,512 单元 · 700 步：壁面分布](standalone-evidence/coarse/wall.png)

![自主网格 · 64,512 单元 · 700 步：阻力和残差](standalone-evidence/coarse/history.png)
