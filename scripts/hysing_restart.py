"""Atomic restart files for the CPU Hysing feedback benchmark."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch


def checkpoint_path(root, stage, settings):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return root / f"{stage}-{key}.pt"


@contextmanager
def checkpoint_lock(path):
    import fcntl

    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_checkpoint(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.stem + ".", delete=False
    ) as file:
        name = file.name
    try:
        torch.save(data, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_checkpoint(path):
    return (
        torch.load(path, weights_only=True, map_location="cpu")
        if path.exists()
        else None
    )


def pack(solver):
    fields = ("alpha", "u", "v", "p", "moments", "time", "_last_dp", "_plic_sweeps")
    state = {name: getattr(solver, name) for name in fields if hasattr(solver, name)}
    if hasattr(solver, "work_history"):
        state["work_history"] = json.dumps(solver.work_history, allow_nan=False)
    return state


def restore(solver, state):
    for name in ("alpha", "u", "v", "p", "moments", "time", "_last_dp", "_plic_sweeps"):
        if name in state:
            setattr(solver, name, state[name])
    if "work_history" in state:
        solver.work_history = json.loads(state["work_history"])
    solver._update_properties()


def warm_start(solver, start, root, settings):
    boundaries = [t for t in (1.0, 1.5, 2.0, 2.5) if start >= 1.5 and t < start] + [
        start
    ]
    for target in boundaries:
        path = checkpoint_path(root, "warm", dict(settings, target=target))
        with checkpoint_lock(path):
            state = read_checkpoint(path)
            if state is not None:
                restore(solver, state)
            steps = 0
            while solver.time < target:
                solver.step(min(target - solver.time, solver.stable_time_step()))
                steps += 1
                if steps % 12 == 0 or solver.time == target:
                    write_checkpoint(path, pack(solver))
            if target == 1.5:
                solver.tp.csf_curvature = "component_facet"
