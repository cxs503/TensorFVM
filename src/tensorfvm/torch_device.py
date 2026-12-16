"""Single-process device selection for PyTorch finite-volume kernels.

Only the explicitly requested vendor extension may be imported. A registered
backend can also be provided by the launch environment. Never rename a device,
install packages, map cuda to another device or retry an operation on CPU.
"""
from importlib import import_module
import re

import torch


EXTENSIONS = {"npu": "torch_npu", "mlu": "torch_mlu", "musa": "torch_musa"}
DEVICE_HELP = "PyTorch device: cpu, cuda:0, npu:0, mlu:0, musa:0 or another registered backend"


def resolve_device(device, *, dtype=torch.float64, local_rank=0):
    """Resolve and exercise a real device in the requested precision."""
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("expected float32 or float64")
    name = str(device)
    match = re.fullmatch(r"([a-z][a-z0-9_]*)(?::([0-9]+))?", name)
    if not match or match[1] in ("meta", "privateuseone"):
        raise ValueError(f"invalid compute device: {name}")
    kind, number = match.groups()
    if kind == "cpu" and number not in (None, "0"):
        raise ValueError("CPU does not have accelerator indices")
    if kind in EXTENSIONS and getattr(torch, kind, None) is None:
        try:
            import_module(EXTENSIONS[kind])
        except (ImportError, OSError, RuntimeError) as exc:
            raise ValueError(f"{name}: cannot load {EXTENSIONS[kind]}: {exc}") from exc
    try:
        if kind == "cpu":
            target = torch.device("cpu")
        else:
            index = int(number) if number is not None else local_rank
            if index < 0:
                raise ValueError("negative device index")
            target = torch.device(kind, index)
            if target.type != kind or target.index != index:
                raise ValueError("device index or type changed")
            module = torch.get_device_module(target)
            if not module.is_available():
                raise ValueError(f"{kind.upper()} device requested but {kind.upper()} is unavailable")
            if hasattr(module, "device_count") and index >= module.device_count():
                raise ValueError("device index out of range")
        # A zero-size allocation does not prove that double arithmetic works.
        one = torch.ones(2, device=target, dtype=dtype)
        delta = 2.**(-35 if dtype == torch.float64 else -15)
        y = ((one + delta) - one).sum()
        if y.device != target or y.dtype != dtype or y.item() != 2*delta:
            raise ValueError("wrong device or insufficient arithmetic precision")
        return target
    except (AssertionError, AttributeError, ImportError, RuntimeError, TypeError,
            ValueError, OSError, OverflowError) as exc:
        raise ValueError(f"{name} cannot execute {dtype} arithmetic: {exc}") from exc


def device_info(target, dtype):
    module = torch.get_device_module(target)
    extension = EXTENSIONS.get(target.type)
    if extension:
        import sys
        plugin = getattr(sys.modules.get(extension), '__version__', None)
    else:
        plugin = None
    return dict(device=str(target), dtype=str(dtype), torch_version=str(torch.__version__),
                extension=extension, extension_version=str(plugin) if plugin is not None else None,
                device_name=(str(module.get_device_name(target.index))
                             if target.type != 'cpu' and hasattr(module, 'get_device_name')
                             else target.type))
