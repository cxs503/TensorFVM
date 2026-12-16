# TensorFVM PyTorch 单设备自检包

本包仅用于 SUBOFF AFF-1 小网格跨设备复跑。包含求解所需的 Python 源文件、两份静态网格和许可证，不含参考流场、可执行文件、设备驱动或密钥。需已有 Python 3.10+、PyTorch 2.7+、NumPy、SciPy、目标设备匹配的 PyTorch 扩展。这里的 `npu:0` 是示例；可改为 `mlu:0`、`musa:0` 或 `cpu`。每种设备用独立进程。不要用将 CUDA 调用改写为其他设备的插件。

从解压后的目录运行，输出目录须为新路径：

```bash
D=/data/tensorfvm-device-check
mkdir -p "$D"
export PYTHONPATH=src TMPDIR="$D" PYTHONDONTWRITEBYTECODE=1
TARGET=npu:0
python scripts/probe_torch_device.py --device "$TARGET" --dtype float64 --output "$D/probe"
python scripts/run_torch_suboff.py --device "$TARGET" --grid cpu-3456/mesh.grid --steps 300 --output "$D/card-3456"
python scripts/run_torch_suboff.py --device "$TARGET" --grid cpu-9216/mesh.grid --steps 400 --output "$D/card-9216"
```

上一步退出码非零则暂停，检查 JSON 错误。只支持单精度时，可显式指定 `--dtype float32` 另建目录排查算子；本机 CPU 单精度未通过完整求解，不可据此验收。设备自检只覆盖算子和首步，不等于稳态收敛。不要把设备库内部的 CPU 回退当成硬件加速，需另用厂商 profiler 确认。

把 probe 和两个 card 目录带回有完整 CPU 基线的机器。在仓库根目录运行，B 为含有完整 cpu-3456 和 cpu-9216 结果的目录，D 为带回的结果目录：

```bash
PYTHONPATH=src python -m tensorfvm.torch_comparison "$D/card-3456" "$B/cpu-3456"
PYTHONPATH=src python -m tensorfvm.torch_comparison "$D/card-9216" "$B/cpu-9216"
```

要求两侧独立收敛，网格、Re 和步数匹配，三项阻力和九项场量各自相对差 <3%。检查 run.json 中设备、精度、源码及环境。测试结果不证明实验精度或生产可用。遵循随附 LICENSE。
