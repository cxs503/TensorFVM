# SUBOFF AFF-1：PyTorch 单设备求解和国产加速卡核验

后续补充：[可选 PCG 融合、两层压力校正与单卡 CUDA 实测](torch-pressure.md)。下文是最初版本的 CPU 记录。

2026-12-15，基于 5510419 的开发分支。这里只报告 **CPU** 实测，国产卡和 CUDA 的执行、性能、厂商驱动内部的算子回退都未核验。先看[最小包操作说明](torch-kit.md)。

## 1. 实现边界

[PyTorch 求解内核](../../src/tensorfvm/torch_suboff.py)由速度、压力、面通量、SST 湍流、Spalding 壁函数、阻力积分组成，不启动 C++ 求解器或 OpenFOAM。边界、物性、无量纲化、松弛及收敛定义见[独立求解器](standalone.md)第 2 节。两条路径共用网格和独立 NumPy 审计，线性求解实现不同。

- NumPy/SciPy 负责主机侧几何、壁距、整数连接和连通性检查。每个内部面共享一份有向通量。按单元填充相邻面索引，使用 `index_select`、逐元素运算、归约，避免依赖厂商稀疏求解库、原子散加或自定义 CUDA 扩展。
- 迭代场保存在目标设备；输运方程用 8 次并行 Jacobi，压力用矩阵无关的对角预条件 CG，逐次检查真实残差。每外步做一次预测和两次非正交校正。停止条件和监控标量需要主机同步。写出、读回和独立核验在 CPU；TFVM1 统一用小端双精度保存，不改变求解精度。
- [设备选择](../../src/tensorfvm/torch_device.py)也供二维、三维圆柱入口使用。先做指定精度的增量算术测试，不指定其他设备重试。CPU 与 CUDA 的原有多进程入口保留；新增厂商入口限定单进程。没有改跨仓库 API。PyTorch 路径尚无多重网格、分布式 SUBOFF 或断点续算，不能套用 C++ 既有的 L6 或实验成绩。

## 2. 本机同网格结果

Linux，PyTorch 2.15.0+cpu，PyTorch 1 线程，C++ 2 线程。Re_L=13,218,056.809580836，首层厚度/L=0.00018，外层距离/L=3。双方分别从均匀场启动，各自生成网格。每行链接到末 20 步残差、末 200 步漂移、独立积分、终场差和哈希。

| 网格 / 步 | C++ Cd | PyTorch FP64 Cd | Cd 相对差 | 压差阻力相对差 | 黏性阻力相对差 | 九场最大相对 L₂ 差 |
|---|---:|---:|---:|---:|---:|---:|
| [24×8×18 / 300](torch-evidence/cpu-3456/audit.json) | [0.139702484021](torch-evidence/cpp-tiny/audit.json) | 0.139703666170 | 0.00084619% | 0.0011114% | 0.00063608% | νt 0.23095% |
| [48×8×24 / 400](torch-evidence/cpu-9216/audit.json) | [0.103504648465](torch-evidence/cpp-medium/audit.json) | 0.103504647993 | 4.56×10⁻⁷% | 3.36×10⁻⁶% | 3.70×10⁻⁷% | νt 3.87×10⁻⁵% |

两侧均要求连续性、方程残差、阻力稳定性及重积分通过，且网格 SHA-256、Re、步数一致。三项阻力以及 U、p、k、ω、νt、内部面 φ、壁面 y⁺、壁面 νt、壁面 Cp 各自差异须 <3%。场误差是非加权相对 L₂，不是逐点百分差。两档 Cd 对网格明显敏感；此表验证实现一致性，**不证明网格无关或相对实验误差小于 3%**。完整场保留在运行目录，仓库只含摘要。

[3,456 单元 FP32 失败记录](torch-evidence/cpu-fp32/audit.json)：300 步 Cd=0.139702521265，很接近基线，但末 20 步最大 p 残差 4.15×10⁻⁵（限 10⁻⁵），局部和全局连续性 1.23×10⁻⁷、1.66×10⁻⁸（限 10⁻⁷、10⁻⁹），独立复核也未通过，退出码 2。不能把单精度自检通过当作本算例通过。

## 3. 设备入口与短测

[设备自检](../../scripts/probe_torch_device.py)在 3,456 单元网格上用已知场 sin(x)+0.4y−0.7z，通过面通量独立构造右端，常系数和变系数各从零开始连续校正 5 次，再跑完整流场首步。压力相对 L₂ 上限 FP64 为 10⁻⁶、FP32 为 10⁻³，首步压力及黏性阻力分量与 C++ 的相对差各 <0.1%。CPU 实测压力最大相对 L₂ 为 [FP64 1.58×10⁻⁹](torch-evidence/selftest-cpu-float64/probe.json)、[FP32 8.68×10⁻⁶](torch-evidence/selftest-cpu-float32/probe.json)。

| 显式设备 | 所需扩展（使用对应厂商已有的匹配环境） | 此次环境 |
|---|---|---|
| `npu:0` | [昇腾 torch_npu](https://github.com/Ascend/pytorch) | 未找到扩展，退出 2 |
| `mlu:0` | [寒武纪 torch_mlu](https://github.com/Cambricon/torch_mlu) | 未找到扩展，退出 2 |
| `musa:0` | [摩尔线程 torch_musa](https://github.com/MooreThreads/torch_musa) | 未找到扩展，退出 2 |

请每种后端使用独立进程和匹配的 Python 环境。服务端未安装新包或改动驱动。检查 run.json 的实际设备、扩展和精度；在真机用厂商 profiler 排查框架内部的 CPU 回退，再谈卡上吞吐、显存和扩展性。

## 4. 复跑和独立核验

在仓库根目录，使用现有 PyTorch、NumPy、SciPy 环境。可选 C++ 基线需 g++/OpenMP，成图需 Matplotlib。每次指定新目录。

```bash
D=/data/fvm-replay
mkdir -p "$D"
export TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/probe_torch_device.py --device cpu --dtype float64 --output "$D/selftest-cpu-float64"
python scripts/probe_torch_device.py --device cpu --dtype float32 --output "$D/selftest-cpu-float32"
python scripts/run_standalone_suboff.py --shape 24 8 18 --steps 300 --output "$D/cpp-tiny"
python scripts/run_standalone_suboff.py --shape 48 8 24 --steps 400 --output "$D/cpp-medium"
python scripts/run_torch_suboff.py --shape 24 8 18 --steps 300 --device cpu --output "$D/cpu-3456" --compare-run "$D/cpp-tiny"
python scripts/run_torch_suboff.py --shape 48 8 24 --steps 400 --device cpu --output "$D/cpu-9216" --compare-run "$D/cpp-medium"
python scripts/report_standalone_suboff.py --run "$D/cpu-3456"
python scripts/report_standalone_suboff.py --run "$D/cpu-9216"
python scripts/run_torch_suboff.py --grid "$D/cpp-tiny/mesh.grid" --steps 300 --output "$D/portable"
python -m tensorfvm.torch_comparison "$D/portable" "$D/cpu-3456"
# 诊断用，当前预计非零退出
python scripts/run_torch_suboff.py --shape 24 8 18 --steps 300 --dtype float32 --output "$D/cpu-fp32"
```

去掉 `--compare-run` 即可仅用 PyTorch 求解。该参数仅在迭代完成后读取对照。使用 `--grid` 时只需可信的 TFVM1 网格，文件不含顶点，不支持直接绘制面片图。[同机固定网格重算](torch-evidence/portable/run.json)与[解析网格重算](torch-evidence/cpu-3456/run.json)的终场 SHA-256 相同。比较命令从两侧的 run.json、mesh.grid、solution/state.bin、solution/history.csv 复核，不读取旧的通过标志；请使用独立运行结果，哈希本身不能证明来源独立。

## 5. 相关回归

沿用上节环境变量。回归覆盖设备选择、压力已知解、失败退出、独立求解器、部分三维求解器与分布式运行时。另在解包后的目录，从静态网格单独完成 CPU 首步自检和 300 步复跑，终场与仓库版相同。

```bash
python -m pytest -q -p no:cacheprovider \
  tests/test_{solver,runtime_3d,body_fitted3d,conservative3d,backend_registry}.py \
  tests/test_{torch_suboff,standalone_suboff,foundation_suboff}.py \
  tests/test_native_{simple3d,viscous3d,sst3d,rans3d,collocated3d}.py \
  tests/test_openfoam_{polymesh,history,parallel_runner}.py tests/test_simplec_mobility.py
ruff check --no-cache src/tensorfvm/{torch_*,solver,solver3d,benchmark_cylinder3d,cylinder,runtime}.py \
  scripts/{run_torch_suboff,probe_torch_device,report_standalone_suboff}.py tests/test_torch_suboff.py
```

176 项通过、39 个子测试通过、1 项 CUDA 跳过、1 条既有 SciPy SparseEfficiencyWarning；不是全仓测试。上述文件 Ruff 0.15.20 检查通过。全仓 `ruff check --no-cache src tests scripts` 另报 797 项，未改无关文件。可在目标机设置 `TENSORFVM_TEST_DEVICE=npu:0`、`TENSORFVM_TEST_DTYPE=float64` 单跑 `tests/test_torch_suboff.py::test_device_probe_cli`，其他单元测试仍使用 CPU。
