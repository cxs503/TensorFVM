# SUBOFF AFF-1：单卡压力求解加速与数值复核

2026-12-16，GeForce RTX 3090、PyTorch 2.14.1+cu130、FP64、单进程单主机线程。沿用 [SIMPLEC/SST 与 TFVM1](torch-device.md) 的几何、物性、边界和收敛判据。以下是同网格**算法对照**，没有以实验阻力验证物理精度。

## 如何选择

- 默认 `--pressure-kernel eager`：保持既有算术和网格接口。也适合没有可用编译器的设备。
- `--pressure-kernel compiled`：把一次 PCG 的邻接取值、面贡献、内积与向量更新作为一个完整张量图交给 `torch.compile`，不是承诺只生成一个 GPU 内核。按网格复用可调用对象，压力系数逐步传入。每 8 次迭代检查停止条件，起始和末尾用未编译算子核对真实残差。首次执行可能需要编译，短任务未必划算；编译错误不重试 CPU。
- `--ring-shape 48 8 24`：可与上述任一模式组合，指定轴向、周向、层数。只适用于 [body_grid](../../src/tensorfvm/standalone_mesh.py) 的有序全周网格，要求双精度。传 `--grid` 时按已有网格校验；未传时用此形状建网。检查单元数、正向面次序和周期接缝，限制轴向 ≤512、层数×轴向² ≤32,000,000，以限制粗层存储。不要用于任意重排的网格。

其中环向校正只给出初值：P 将每个周向环上的一个值复制到所有扇区，先叠加 P(PᵀAP)⁻¹Pᵀr，再在**原三维网格**重算残差、做 PCG。周向内部边在粗矩阵中相消；其余导通系数按轴向、径向求和，出口锚定项求和。粗矩阵按层分块三对角，每外步做一次 Cholesky 块消元，三次压力求解复用。它不是通用 AMG，也不强制整个流场轴对称。当粗校正已满足目标时，历史中的 PCG 次数可以为零。所有模式均保留原三维输运、压力通量、SST、壁面和阻力积分。

原型在 4,128,768 单元第 5 步的 y⁺ 相对 L₂ 差曾达 5.70%，没有采用该配置。环向模式将 PCG 相对于**校正前**残差的目标从 10⁻³ 收紧至 10⁻⁵，真实残差相对限值从 10⁻² 收紧至 10⁻⁴；绝对项与原来相同。没有修改常规模式或放宽收敛门槛。对非轴对称流动，粗校正可能收益很小。实际运行要结合收敛历史比较，不能把短测速度直接外推到稳态。

## 大网格短时性能

[计时脚本](../../scripts/benchmark_torch_suboff.py) 在同一进程中依次运行 eager、融合、融合加环向校正，各自冷启动 5 步。CUDA 前后同步，取第 3–5 步的墙钟均值，排除建网、初始化、前两步和场量导出。每档一组，编译缓存可复用，不能据此比较冷编译耗时。第 5 步八场最大差为相对 eager 的非加权 L₂ 百分比，含所有面上的通量和壁面数组，不含壁面 Cp。点击单元数查看每步与完整 5 步合计。

| 网格单元 | eager s/步 | 融合 s/步 | 融合+环向 s/步 | 相对 eager 倍数（两种） | 八场最大差（两种） |
|---|---:|---:|---:|---:|---:|
| [1,032,192](torch-evidence/gpu-pressure-1032.json) | 2.216 | 0.860 | 0.349 | 2.58 / 6.35 | 0.00711% / 0.08871% |
| [4,128,768](torch-evidence/gpu-pressure-4129.json) | 12.641 | 4.576 | 1.266 | 2.76 / 9.99 | 0.05530% / 0.10628% |

**没有验证大网格稳态收敛。** 第 5 步仍处在启动过渡期，阻力系数甚至为负，不能作为阻力预测使用。随着周向不均匀性增加，三维 PCG 的修正代价会变化。

## 同网格完整回归

分别从均匀初场启动，与原生 PyTorch GPU eager 基线 (3ed2e32) 的同网格、同步数结果比较。使用 [独立审计](../../src/tensorfvm/standalone_audit.py) 和 [同网格比较](../../src/tensorfvm/torch_comparison.py) 重新核对数据、连续性、末 20 步残差、末 200 步漂移和壁面力。两侧均收敛，三项阻力与九项场量各自相对差均小于 3%。

| 融合 + 环向校正 / 审计 | 步 | Cd | Cd 相对差 | 九场最大相对 L₂ 差 | 网格和源码追溯 |
|---|---:|---:|---:|---:|---|
| [3,456](torch-evidence/gpu-rings-3456/audit.json) | 300 | 0.139704005670 | 0.000180% | 0.046762% | [run](torch-evidence/gpu-rings-3456/run.json) |
| [9,216](torch-evidence/gpu-rings-9216/audit.json) | 400 | 0.103504647986 | 3.52×10⁻⁸% | 1.29×10⁻⁷% | [run](torch-evidence/gpu-rings-9216/run.json) |

## 复跑

仓库根目录，指定新的输出目录，使用已有 CUDA PyTorch、NumPy、SciPy 和匹配的编译后端。只验证了这张 NVIDIA 卡的加速性能，没有验证国产卡或多卡；本机 NVML 初始化告警不影响此次 CUDA 求解，未修改驱动。

```bash
D=/data/tensorfvm-pcg-replay
mkdir -p "$D"
export PYTHONPATH=src TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_CACHE_PATH="$D/cuda" TORCHINDUCTOR_CACHE_DIR="$D/inductor" TRITON_CACHE_DIR="$D/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1
python scripts/run_torch_suboff.py --device cuda:0 --shape 24 8 18 --steps 300 --output "$D/base"
python scripts/run_torch_suboff.py --device cuda:0 --grid "$D/base/mesh.grid" --steps 300 \
  --pressure-kernel compiled --ring-shape 24 8 18 --compare-run "$D/base" --output "$D/fast"
# 另一档改成 48 8 24 和 400 步，并换新输出目录。
python -c 'import sys; from tensorfvm.standalone_mesh import body_grid, write_grid; write_grid(sys.argv[1], body_grid(256,192,84))' "$D/full.grid"
python scripts/benchmark_torch_suboff.py --grid "$D/full.grid" --steps 5 \
  --ring-shape 256 192 84 --output "$D/timing"
# 另一档改成 192 96 56，并换新网格和输出目录。
python -m pytest -q -p no:cacheprovider tests/test_{torch_suboff,standalone_suboff,foundation_suboff}.py
```

本次上述范围 50 项测试通过，含非轴对称已知解、粗层投影、周期接缝检查、真实残差拒绝和编译调用测试；不是全仓测试。大网格及终场保留在运行目录，仓库只放审计摘要和计时记录。
